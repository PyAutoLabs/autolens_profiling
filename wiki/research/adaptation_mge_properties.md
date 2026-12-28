# Are the Gaussian-light (MGE) likelihoods repeatable, finite across their priors and smooth?

Three cards from `pyauto-brain adaptation suggest`: `check-imaging-mge`, `check-group-mge` and
`check-multi-galaxy-mge`, worked in the shift of 2026-12-27. The plan below was committed before any of
the three likelihoods was checked.

## Answer

| Likelihood | Repeatable | Finite in 256 prior draws | Smooth at the ordinary points | By the rule |
|---|---|---|---|---|
| Imaging (Euclid) | yes, 3e-11 | yes | yes, both | **yes**, but it bends at the exact truth |
| Group (Euclid) | yes, 7e-12 | yes | yes, both | **yes** |
| Several galaxies (HST) | yes, 3e-11 | yes | first yes, second no | **no** |

- **No steps.** Nothing jumps, so nested sampling is unlikely to be affected (not tested with a sampler).
- **There are sharp bends,** where the slope changes by a large factor within a tiny move. They matter to a
  sampler or an error estimate that uses gradients.
- **Cause: the narrowest source Gaussians,** which start at 0.0001 arcsec by default. Starting them at 0.003
  arcsec or more removed every bend found. 0.001 did not.

The plans and runs follow in the order they happened. The first plan was committed before any likelihood was run,
and each follow-up before its own runs.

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

## At the ordinary point: yes for all three

Run 2026-12-27, 10:42 to 10:55 UTC. Records: `results/misc/hazards/mge_properties/`.

| Check | Imaging | Group | Several galaxies |
|---|---|---|---|
| Same model again (second call, fresh compile, two batches) | 3e-11 | 7e-12 | 3e-11 |
| 256 prior draws | 255 finite, 1 rejected, 0 failed | 256 finite | 256 finite |
| At and just inside the prior limits | 10 finite, 14 rejected, 0 failed | no limits | no limits |
| Six standard slices | 6 smooth | 6 smooth | 6 smooth |
| Six prior-width slices | 6 smooth | 6 smooth | 6 smooth |

By the rule the answer is **yes** for all three. The rejected models have an ellipticity of 1 or more.

**At the exact truth** the several-galaxy likelihood is smooth in all twelve slices. The group has one kink,
at the circle, as predicted. **The imaging likelihood has two kinks that are not at a circle**: its lens and
source there have |e| of 0.05 and 0.11, and the kinks are 0.0005 and 0.00004 away from the truth along the
slice. That was not predicted.

**What the check cannot see.** It compares an irregularity with the range of the slice. The wide slices span
up to 15,000 in log likelihood, so a step of 1 or more would pass as smooth.

## Follow-up, planned before its runs: are there steps the check misses?

**Why.** The two unexplained kinks, and the blind spot above.

**Suspected cause, a guess.** The narrowest Gaussian of an MGE is 0.0001 arcsec wide by default
(`mge_model_from`, `sigma_min`), against 0.025 to 0.1 arcsec between the points where light is evaluated. It
is zero unless its centre falls almost on one of those points. So as a centre moves, the Gaussian should
switch on and off. The imaging cell has this default for lens and source. The group and several-galaxy cells
have it for the source only. Their lens light starts at a tenth of a pixel, as the workspace has done for
lens light since August 2026.

**Method.** `scripts/misc/hazards/step_hunt.py`, from the ordinary point. Each parameter is walked over one
prior width either side in 320 models. The three most irregular intervals are divided by 31 again and again
down to 1e-8 widths. Imaging: all 8 parameters. Group and several galaxies: five each, one of each kind
(source centre, source ellipticity, lens light centre, Einstein radius, shear). Then the same with every MGE
starting at 0.01 arcsec (`--sigma-floor 0.01`), and nothing else changed.

**Rule.** A step is a change of at least 0.01 in log likelihood, beyond the local trend, inside an interval of
1e-5 prior widths.

- A step in a likelihood as shipped turns its answer above into **no**: the card asks whether it is smooth, and
  the first check missed it.
- The cause is confirmed if the likelihoods with steps have none with the 0.01 floor. It is refuted if the
  steps stay. Anything between is reported as partly explained.

**Prediction.** Steps along the source centre in all three, and along the lens centre in imaging only. None
with the floor.

**Not covered.** Only three places per walk are followed, so the hunt gives examples of steps, not their number.

**Stop** after these six runs, or 30 minutes of running.

## The hunt found no steps: the prediction was wrong

*Added 2026-12-28:* the hunt could not see a step in the first or last interval of a part. With that repaired, the imaging and
several-galaxy hunts below were repeated at the same points, and still found no step
(`results/misc/hazards/step_hunt_repeated/`). The group hunt and those with a wider source floor were not repeated.

Run 10:57 to 11:24 UTC. Records: `results/misc/hazards/mge_properties/step_hunt/`.

| Likelihood | Parameters walked | Places followed | Steps of 0.01 or more | Largest change inside 1e-5 prior widths |
|---|---:|---:|---:|---:|
| Imaging | 8 | 24 | 0 | 4e-4 |
| Group | 5 | 15 | 0 | 1e-10 |
| Several galaxies | 5 | 15 | 0 | 6e-7 |

The walks spanned up to 64,000 in log likelihood. So the answers above stand: **yes** for all three. With the
0.01 floor there are none either. The group run with the floor was cut off by its time limit after two of its
five parameters. It was not repeated, because there was no group step to explain.

**But the imaging likelihood does bend sharply.** Along the source centre its slope changes within 2e-4 prior
widths (0.00006 arcsec), which left 2.4 in log likelihood beyond the local trend at one place, far from the
best fit. With the floor the most at that width was 0.02. A pilot look at that place showed one narrow source
Gaussian, about 0.001 arcsec wide, whose brightness rises from 59 to 192.

The two imaging "kinks" at the truth look the same. Sampled more finely their slope change keeps shrinking, or
takes many samples to complete, where the group's kink at the circle keeps its full 0.67 at every spacing.

## Second follow-up, planned before its runs: do the narrow Gaussians make the sharp bends?

**Method.** The standard checks and the prior-width slices again, imaging, at the exact truth, where the two
bends are. Three runs that differ only in the narrowest Gaussian: 0.01 arcsec for lens and source, for the
source only, and for the lens only.

**Rule.** The narrow Gaussians are the cause if all twelve slices are smooth with both floored. Whichever single
floor also gives twelve smooth slices names the galaxy. If a bend stays with both floored, they are not the
cause, or not the only one.

**Prediction.** Smooth with both, and with the source only.

**Stop** after these three runs.

## The bends come from the narrow source Gaussians

Run 11:27 to 11:30 UTC. Records: `results/misc/hazards/mge_properties/at_truth_floor/`.

| Narrowest Gaussian | Standard slices | Prior-width slices | Log likelihood at the truth |
|---|---|---|---:|
| 0.0001 arcsec, lens and source (as shipped) | 1 bend, 5 smooth | 1 bend, 5 smooth | 8020.7 |
| 0.01 arcsec, lens and source | 6 smooth | 6 smooth | 8021.7 |
| 0.01 arcsec, source only | 6 smooth | 6 smooth | 8020.0 |
| 0.01 arcsec, lens only | 2 bends, 4 smooth | 1 bend, 5 smooth | 8022.6 |

By the rule the narrow Gaussians are the cause, and the source's are the ones. (The two single-galaxy rows were
first run with a switch that did nothing. A unit test caught it, and those runs were thrown away and repeated.)

**How big is a bend?** In the narrow slice the slope falls from 22,000 to 11,000 within 0.0002 prior widths, but
the log likelihood moves by less than 0.01 from a smooth curve. In the wide slice, between models 44 times
further apart in prior widths, it is 0.3. Changes that small should not matter to nested sampling. A sampler that uses gradients sees its slope halve, and curvature is unreliable: at the ordinary point the
Hessian of the shipped likelihood is asymmetric by 11%, against 0.02% at the truth with the source floor.

**For a human to weigh.** Source Gaussians keep the 0.0001 default on purpose (decision of 2026-08-04: lensing
samples the source more finely than the pixels). This is a cost of that choice. A floor for sources between
the two was not tried, and one fixed image pair says nothing about real sources with small bright cores.

**Not covered.** Only the Euclid imaging cell showed bends, and only it was tested for the cause. The two points
differ between the Hessian numbers above, so that comparison is an indication, not a test.

## A second point turns the several-galaxy answer into no

Planned in [adaptation_point_and_cluster_properties.md](adaptation_point_and_cluster_properties.md) before it
was run, because every "yes" above rested on one point. Run 11:49 to 11:57 UTC, `--point-seed=1`.

| | Imaging | Group | Several galaxies |
|---|---|---|---|
| Standard slices | 6 smooth | 6 smooth | 5 smooth, **1 not** |
| Prior-width slices | 6 smooth | 6 smooth | 6 smooth |

The slice that fails is a wide one, which spans 17,600 in log likelihood. It has a sharp bend 0.007 from the test
point, where the slope changes by 160,000 over about 0.00004, and a weaker one at 0.018. By the rule set before the
run, the answer for several galaxies becomes **no**, at some ordinary points. Repeatability and the prior draws
are as before.

## Third follow-up, planned before its runs: is it the same cause, and is it a step?

**Method.** Several galaxies, the same second point. (1) The step hunt along the slice that failed, as shipped.
(2) The same hunt with the source Gaussians starting at 0.01 arcsec. (3) The standard checks and prior-width
slices with that floor.

**Rule.** It is a step if the hunt finds 0.01 left inside 1e-5 of the walk's half width, else a bend. The narrow
source Gaussians are the cause if all twelve slices are smooth with the floor. If the slice still fails, they are
not the whole cause here.

**Prediction.** A bend, and gone with the floor.

**Stop** after these three runs.

## Same cause, and a bend rather than a step

Run 11:57 to 12:02 UTC. Records: `results/misc/hazards/mge_properties/second_point/`.

- **Not a step.** The hunt found nothing left above 1e-9 in either likelihood.
- **Same cause.** With the source Gaussians starting at 0.01 arcsec, all twelve slices are smooth, and the largest
  irregularity of the slice that failed falls from 45 to 0.2 in log likelihood.

So the narrow source Gaussians bend both likelihoods that were tested for it: imaging at the exact truth, and
several galaxies at the second point. The imaging answer stays **yes** by the rule, which only the ordinary points
decide. But its two bends are at a model 0.003 prior widths from one of those points, and not at a circle, so that
yes means "smooth at the two points tried", not "smooth".

## Fourth follow-up, planned before its runs: how low can the source floor be?

**Why.** Sources keep the 0.0001 default so that a magnified source is not blurred. A lower floor would cost less.

**Method.** The standard checks and prior-width slices at the two places that bend, with the source Gaussians
starting at 0.003 and at 0.001 arcsec. Four runs.

**Rule.** A floor is enough if all twelve slices are smooth in both likelihoods.

**Prediction.** 0.003 is enough and 0.001 is not: the bend looked at earlier came from a Gaussian 0.001 wide.

**Stop** after these four runs. No default is proposed from two datasets.

## A source floor of 0.003 arcsec is enough here, 0.001 is not

Run 12:02 to 12:14 UTC. Records: `results/misc/hazards/mge_properties/source_floor/`. The table counts the slices,
of twelve, that are not smooth.

| Source Gaussians start at | Imaging, at the truth | Several galaxies, second point |
|---|---:|---:|
| 0.0001 arcsec (as shipped) | 2 | 1 |
| 0.001 arcsec | 2 | 1 |
| 0.003 arcsec | 0 | 0 |
| 0.01 arcsec | 0 | 0 |

As predicted. The last run was cut off by a time limit the first time, before it gave a result, and was run again
with a longer one.

**What this does not show.** Two simulated datasets, one point each. The spacing of the light grid sets which
Gaussians are too narrow, so another instrument, over-sampling or magnification may need another floor. No fit was
run, so neither the gain for a gradient sampler nor the cost for a compact source is measured.
