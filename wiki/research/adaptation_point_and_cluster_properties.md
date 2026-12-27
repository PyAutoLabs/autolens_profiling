# Are the image-plane point source and the cluster likelihoods repeatable, finite and smooth?

Three cards from `pyauto-brain adaptation suggest`: `check-point-source-image-image-plane`,
`check-cluster-source-plane` and `check-cluster-image-plane`, worked in the shift of 2026-12-27. The plan
below was committed before any of them was checked.

## Plan, written before the runs

**What was known.** Finite differences of both image-plane likelihoods are zero at small steps, while autodiff
is not (November 2026). The point solver returned positions from a finite grid of triangles, so the likelihood
is constant between steps. Both were measured with that triangle solver. Since then the cluster cell uses the
certified solver, and nobody has checked whether that one is smooth. How large the steps are was not recorded.

**Question.** Is each likelihood, with the solver its cell uses today, repeatable, finite across its priors and
smooth?

**Method.** The six property checks (`scripts/misc/hazards/`) through a new `--properties` flag, plus the six
prior-width slices and the step hunt of [adaptation_mge_properties.md](adaptation_mge_properties.md). JAX on
CPU, fp64, instrument `simple`, the solved source centre, library `main`. The point is a draw from the central
20% of every prior (seed 235), because the prior medians are the truth and the truth is symmetric.

| Likelihood | Solver that decides | Also run, for comparison |
|---|---|---|
| Point source, image plane | triangle (0.001 arcsec) | certified |
| Cluster, source plane | none needed | |
| Cluster, image plane | certified | triangle |

**Decision rule,** for each likelihood with its deciding solver, as in the MGE plan:

- **Yes:** the same model never changes by more than 1e-6 in log likelihood, none of 256 prior draws fails
  numerically, all twelve slices are `smooth` or `below_rounding`, and the hunt finds no step of 0.01.
- **No:** any one is broken. A slice breaks it when it is `broken`, `jump`, `rough`, `spike`, `kink` or `flat`.
- **Unclear:** anything else.

**Report the size of the steps**, from the hunt: a step far below 1 does not affect nested sampling.

**Prediction.** Triangle: not smooth in both cells. Certified: smooth in both. Cluster source plane: smooth.

**Not covered.** The free-source fit classes, Pandora and MACS J0416, GPU, and wide priors: these cells have narrow
priors centred on the truth, so no draw comes near losing an image.

**Stop** after one run of each of the five rows, or 30 minutes of running for each card.
