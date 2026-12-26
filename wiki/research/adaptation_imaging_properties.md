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

## At the exact truth: not smooth, for both

| Check | Rectangular | Delaunay |
|---|---|---|
| Same model again, 24 calls | identical | identical |
| 256 prior draws | 254 finite, 2 rejected, 0 failed | 254 finite, 2 rejected, 0 failed |
| At and just inside the prior limits, 36 models | 24 finite, 12 rejected, 0 failed | 24 finite, 12 rejected, 0 failed |
| Six slices | 3 spikes, 2 rough, 1 jump | 4 jumps, 2 spikes |

The rejected models have an ellipticity of 1 or more, which the profiles decline on purpose.

By the rule the answer is **no** for both, on smoothness alone.

**The rectangular spike is one point.** In every narrow slice the log likelihood at the true model itself is
0.3 to 0.5 higher than right beside it, on both sides. The true lens is symmetric about a diagonal of the
image, so mirrored pixels tie in the source plane, and the mesh ranks them. The library documents this step
(`create_transforms_rank`, PyAutoArray#781). A search would never draw that model, so this point says too
little about the rectangular likelihood.

## Follow-up, planned before its runs

**Change.** The same checks at a model near the truth, with each lens parameter moved by about 0.003 prior
widths (seed 0) to break the symmetry. The result above stands.

**Rule.** The same. If the rectangular slices are then smooth, the answer is "no, but only at symmetric
models". Report the size of any step in log likelihood, because a step far below 1 does not affect nested
sampling but does affect a sampler that uses gradients.
