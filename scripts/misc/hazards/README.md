# Numerical-hazard profiling

This instrument records numerical properties that change how a likelihood
surface behaves under sampling: flat saturations, non-finite derivatives,
backend divergence, and scale-dependent conditioning mechanisms. It complements
the runtime profiles; a fast evaluation is not sampler-friendly if its surface
contains a NaN gradient or a broad plateau.

Reusable detectors live here, independent of what they inspect. Dataset-specific
fixtures and cells belong under `scripts/<dataset>/<model>/`. A finding carries
its tier as metadata and declares one subject scope:

- `component` — a profile or lensing calculation, with no dataset;
- `matrix` — synthetic linear-algebra inputs, with no dataset;
- `likelihood` — a real dataset and complete likelihood (phase 2).

The model-specific guides are [rectangular imaging](../../imaging/rectangular/hazards.md)
and [MGE imaging](../../imaging/mge/hazards.md). Component and synthetic-matrix
probes here are dataset-free; their model names do not establish applicability
to an imaging likelihood. Shared positions-penalty probes likewise retain their
method scope until an exact setup binding is justified.

Risk is typed. The schema uses `prior_mass`, `epsilon_neighbourhood`,
`reachability`, or `error_curve`; it never forces measure-zero and continuous
hazards through Monte Carlo prior volume.

## Running

From the repository root:

```bash
python scripts/misc/hazards/scan.py
python scripts/misc/hazards/scan.py --subject component --backend jax
python scripts/misc/hazards/scan.py --subject likelihood
python scripts/misc/hazards/scan.py --check
```

The normal scan writes per-check JSON/PNG pairs and the generated seed summary
under `results/misc/hazards/`. `--check` re-runs the reproducers without writing and
returns non-zero when a new semantic finding ID appears. A moved source anchor
does not create a new finding; persistence comes from the reproducer, while the
token fingerprint helps relocate the implementation.

## Property checks of a likelihood

The findings below each describe one known problem. The property checks ask the same six questions
of any likelihood in the catalogue (autolens_profiling#570):

| Check | Evaluations | Question | Verdict |
|---|---:|---|---|
| `repeatability` | 30, or 24 when nothing is compiled (numba) | Does the same model give the same answer again, freshly compiled and in a batch? | Fails if one route gives a value and another none; a batch that raises, or has the wrong shape, gives none. An exact repeat passes. Any other change needs `repeat_abs_v1` |
| `prior_finite` | 256 | Do models drawn from the prior give a finite value? | Any numerical failure fails |
| `parameter_limits` | 2 per limit | Does each parameter give a finite value at, and just inside, its prior limits? | Any numerical failure fails |
| `smoothness` | 246, plus up to 489 for a slice with an irregularity | Is it smooth along three directions, at two window sizes? | Any numerical failure fails. The rest needs `irregularity_v1`, `rounding_floor_v1` and `repeat_abs_v1` |
| `mock_truth` | 32 | At the true model, is chi-squared what the noise implies? | Any numerical failure fails. The bias needs `mock_bias_se_v1` |
| `local_shape` | 2 gradients per parameter | Which parameters does the likelihood constrain least? | Any numerical failure fails. Otherwise it only reports, as `inconclusive`: no limit on the condition number is set. It needs two or more parameters |

Run them with a runtime script's `--properties` flag. Twelve scripts that have it:

```bash
export JAX_ENABLE_X64=True
python scripts/weak/isothermal/likelihood_runtime.py --properties
python scripts/point_source_source/source_plane/likelihood_runtime_solved.py --properties
python scripts/imaging/rectangular/likelihood_runtime_numba.py --properties
python scripts/imaging/delaunay/likelihood_runtime_numba.py --properties
python scripts/imaging/mge/likelihood_runtime.py --properties
python scripts/group/mge/likelihood_runtime.py --properties
python scripts/multi_galaxy/mge/likelihood_runtime.py --properties
python scripts/group/delaunay/likelihood_runtime_numba.py --properties
python scripts/group/rectangular/likelihood_runtime_numba.py --properties
python scripts/point_source_image/image_plane/likelihood_runtime_solved.py --properties
python scripts/cluster/source_plane/likelihood_runtime.py --properties
python scripts/cluster/image_plane/likelihood_runtime.py --properties --standard-size
```

The MGE, image-plane point and cluster scripts take more flags. `--at-truth` uses the exact truth, where some profiles are
perfect circles, instead of the cell's ordinary point. `--prior-width-slices` repeats `smoothness`
along directions that move every parameter in proportion to its prior width, and writes
`properties_prior_width_slices.json` beside the witness. `--step-hunt` looks for steps of a fixed size
(`step_hunt.py`) instead of running the checks, and needs `--output-path`.

The numba scripts of the pixelized `group`, `multi_galaxy` and `multi_galaxy_hard` cells take the same flags, except the
last. For a group cell, `pixelized_steps.py` finds what changes at each step of a finished run, and
`pixelized_failed_draws.py` why prior draws failed.

Each writes a `properties.json` under the gitignored `output/properties_local/`, or to
`--output-path`. The catalogue reads the ones committed in a cell's results folder.

- **Tolerances** are in one table, `TOLERANCES` in
  [`tooling/property_witness.py`](../tooling/property_witness.py). A human agrees each one, for every
  likelihood or for some families (`agreed_for`, by `dataset_type`). A check that needs a tolerance
  not agreed for its likelihood is `inconclusive`, and still reports its value and what the
  tolerance would say. Agreed on 2026-12-22:

  | Tolerance | Agreed for |
  |---|---|
  | `irregularity_v1`, `rounding_floor_v1`, `hessian_asymmetry_v1` | every likelihood |
  | `repeat_abs_v1` | weak lensing and source-plane point sources, the two measured so far |
  | `mock_bias_se_v1` | weak lensing |

  `smoothness` also needs `repeat_abs_v1`, so for now it is `inconclusive` for other likelihoods.
  A pixelised cell filed under an agreed family must be checked before its verdicts are relied on.
- **Rejected models are not failures.** A model is rejected when it breaks one of the model's
  assertions, when NumPy declines to build it (an ellipticity of 1 or more, for example), or when
  the NumPy or numba likelihood raises `FitException`. A `FitException` raised from another error,
  or while handling one, such as a failed matrix decomposition, is a failure. Compiled JAX code
  cannot decline a model, so one that the NumPy likelihood would decline only while it is evaluated
  may be a NaN, which counts as a failure, or a finite value, which is not noticed. An error inside
  a JAX callback, such as the one that runs qhull for a Delaunay mesh, is a failure of the model
  that caused it. An error while JAX traces the likelihood is a failure of every model.
  `declined_but_finite` in `prior_finite` counts the models NumPy declined to build to which JAX
  gives a finite value.
- **Shapes of a slice.** `smooth` at the sampled scale; `jump`, a step in value; `kink`, a sudden
  change of slope; `spike`, a sharp dip or peak; `rough`, noise at every spacing; `flat`; `broken`,
  a numerical failure. `unresolved` and `interrupted` (a rejected model) mean the slice could not be
  judged. `below_rounding` is a narrow slice with no change above rounding where the wide slice's
  curve predicts none; it does not count against the likelihood. If a change was predicted the slice
  is `flat`, and if the wide slice is not smooth or is level around the point, or the prediction is
  within twice the rounding floor, it is `unresolved`. The gradient check's `no_plateau` directions
  are usually `jump`, `kink` or `rough` here, and its `zero` directions are `flat`.
- **Finer sampling.** A smooth feature 2 to 4 samples wide looks irregular at first. Up to three
  irregular places in a slice are sampled again, 5, 25 and 125 times more finely. The irregularity
  of a smooth feature falls fast and that of a jump does not, so only one that outlasts all three
  is called a break. Anything still undecided is `unresolved`, never failed. That includes some
  sharp dips and cusps, depending on where the samples fall. `extra_evaluations` counts these
  samples. The constants of this rule are fixed, and listed at the top of `property_witness.py`. No
  human has ruled on them.
- **What `smoothness` cannot see.** Structure narrower than the sample spacing (1/40 of each window)
  that falls between samples, or smaller than `irregularity_v1` times the slice's range. A jump must
  be about 0.2% of the slice's range to be seen, and one of 0.2% on a sloping background is missed.
  A smooth step narrower than about 1/50 to 1/100 of a spacing can read as a spike, and one narrower
  still as a jump.
- **Rounding.** The floor is 64 rounding units of the largest log-likelihood in the slice. Larger
  terms that cancel inside a likelihood, as in `(1e6 - x) - 1e6`, round more coarsely, and that
  cannot be known from outside. An irregularity below `repeat_abs_v1` is therefore `unresolved`.
  Such terms with a tiny curvature can also make a narrow slice read as `flat`.
- **Shapes of a direction.** The counts put each of the three directions in one class, the most
  serious its two slices show: `jump`, then `rough` (which includes `kink` and `spike`), then
  `flat`, then `smooth`. A direction with a slice that could not be judged is left out, unless its
  other slice shows a jump or roughness, so the four counts add up to the directions assessed.
- **A result describes one backend.** A numba result says nothing about the JAX likelihood.
- **Mock data** have the noise level of the dataset the cell fits, and the witness records it. They
  can show a problem, but not that a full fit is calibrated. The witness gives a detectable bias: one
  the run finds about 9 times in 10 with many degrees of freedom, as few as half at 6, and fewer
  below.

These checks only measure. Causes and fixes of gradient problems belong to the
[gradient correctness sweep](../../../wiki/research/gradient_correctness_sweep.md).

The checks are in `properties.py`, on plain callables. `property_cell.py` connects them to a real
model and analysis. To add a likelihood, give its runtime script the same `--properties` branch.

## Findings

<!-- BEGIN auto-table:hazards -->
| Finding | Subject | Hazard | Risk basis | Backends |
|---|---|---|---|---|
| `component.ell_comps.magnitude-saturation` | `component` | `saturation` | prior_mass, reachability | numpy, jax |
| `component.isothermal.near-spherical-saturation` | `component` | `saturation` | epsilon_neighbourhood, reachability | numpy, jax |
| `component.mge.faddeeva-seam-gradient` | `component` | `nonsmooth_objective` | error_curve, reachability | jax |
| `component.mge.spherical-clamp-bias` | `component` | `backend_divergence` | error_curve, reachability | numpy, jax |
| `component.power-law.series-vs-hyp2f1-divergence` | `component` | `backend_divergence` | error_curve, reachability | numpy, jax |
| `component.spherical-geometry.radial-sqrt-gradient-at-zero` | `component` | `nonfinite_gradient` | epsilon_neighbourhood, reachability | jax |
| `likelihood.imaging-pixelization.absolute-conditioning-floors` | `likelihood` | `conditioning_floor` | error_curve, reachability | numpy |
| `likelihood.imaging-pixelization.nnls-active-set-kinks` | `likelihood` | `active_set` | epsilon_neighbourhood, error_curve | numpy |
| `likelihood.positions-penalty.argmax-switch` | `likelihood` | `nonsmooth_objective` | error_curve, reachability | jax |
| `likelihood.positions-penalty.interior-plateau` | `likelihood` | `zero_gradient_region` | error_curve, reachability | jax |
| `likelihood.positions-penalty.threshold-hinge` | `likelihood` | `nonsmooth_objective` | error_curve, reachability | jax |
| `matrix.curvature.absolute-diagonal-floor` | `matrix` | `conditioning_floor` | error_curve, reachability | numpy, jax |
<!-- END auto-table:hazards -->

The tier-1 slice intentionally proves four shapes rather than scanning the full
`component × backend` matrix:

1. `ell_comps` and Isothermal saturation;
2. the measure-zero radial `sqrt` gradient at `r=0`;
3. PowerLaw `hyp2f1` versus the fixed 20-term JAX series;
4. the absolute curvature-diagonal floor on synthetic matrix scales.

The PowerLaw finding has a bounded convergence study in
`power_law_omega.py` and
`results/misc/hazards/component/power_law/omega_convergence.json`. The 20-term
series exceeds `1e-4` angular error over 5.7% of the packaged default prior.
A fixed-bin counterfactual retains reverse-mode differentiation and `vmap`, but
covering the live `0.999` ellipticity clamp requires 10,240 terms and was 125x
slower than the current path there on the recorded CPU run. The complete 7x7
`FitImaging` fixture moved by at most 0.0056 log-likelihood units. That evidence
does not support routing the high-cost counterfactual into PyAutoGalaxy; the
stable finding remains profiling evidence.

The two `component.mge` findings have their own bounded study in `mge_faddeeva.py` and
`results/misc/hazards/component/mge/faddeeva_audit.json` (issue PyAutoGalaxy#600, phase A). The JAX
Faddeeva routine's three `xp.where` regions leave its derivative discontinuous by up to 5.8e-5
relative at the `r2 = 2.5` seam, and finite differences of the JAX deflection field diverge as the
step shrinks (58-96 of 15,361 grid points wrong by more than 1 % at `h <= 1e-6`) while the same
comparison in a crossing-free parameter direction stays smooth to 2.9e-11. The kinks are not
measurable further downstream: on a 2000-step `centre_x` transect and on a bounded `FitImaging`
gradient the autodiff gradient is no rougher than the smooth-path baseline. The spherical clamp
biases every `*Sph` MGE-routed profile by 6.3e-5 (gNFWSph) / 1.1e-4 (Gaussian) relative, with a
spurious cross-axis deflection reaching 1.45e-4". The full verdict - lift the clamp on JAX, replace
the routine with the seam-free Weideman N=32 series (1.9e-13 accurate, 0.745x the cost) - is in
`wiki/campaigns/lens/deflections/numpy_deflections_cpu_ledger.md`.

Phase B implemented both. On a PyAutoGalaxy checkout carrying that change `scan.py --check
--subject component` reports both `component.mge` findings **resolved**: the routine's derivative
now steps across the former `r2 = 2.5` boundary by exactly the amount `w'` genuinely moves there
(excess factor 1.000, against 2.28e4 for the routine it replaced), and a spherical profile's
deflection is purely radial again (cross-axis 5e-16", against 1.4e-4"). Each reproducer gates on
that mechanism rather than on an error magnitude, so the verdict does not depend on a tuned
threshold; both gates still fire against the pre-phase-B library. The records and index rows are
kept - they remain true of the released library until the change ships - and the after-state
numbers are the "After phase B" section of the note.

Tier 2 adds a full [`FitImaging` cell](../../imaging/rectangular/hazards.md) around a
rectangular source inversion. The generated
`component/profile_registry_coverage.json` records public classes from `al.lp`,
`al.lp_linear`, `al.lmp`, and `al.mp`, de-duplicating aliases without running a
full profile-by-backend matrix.

The first index consumer is `scripts/misc/likelihood_runtime/aggregate.py`.
`comparison.json` includes a `hazard_findings` list for the
`imaging/pixelization` cell. A missing or invalid hazard index produces an empty
list plus a warning so runtime aggregation remains available.
