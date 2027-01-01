# Are the interferometer likelihoods repeatable, finite across their priors and smooth?

Three cards from `pyauto-brain adaptation suggest`: `check-interferometer-mge`, `check-interferometer-delaunay`
and `check-interferometer-rectangular`, worked in the shift of 2026-12-28. The plan below was committed before any of
the three likelihoods was checked, and each follow-up before its own runs.

## Answer

- **Gaussian light (MGE): yes** on this small dataset. It repeats, is finite and is smooth at all three points tried.
- **Rectangular mesh: no.** It repeats exactly, but some prior draws cannot be solved and no standard slice is smooth.
- **Delaunay mesh: no,** for the same two reasons, and both are worse.

"Signal" is the same `sma` dataset with 400 times less noise. As shipped, `sma` has a total signal-to-noise of 0.33,
so passing on it means little.

**Changed later the same day, by the human's decision:** `sma` itself now has the lower noise, 2.6 per visibility. In this note
"`sma`" is the old dataset and "with signal" is what `sma` is now.

| First ordinary point | MGE | Rectangular | Delaunay |
|---|---|---|---|
| Largest change on repeating, `sma` / with signal | 0 / 4e-12 | 0 / 0 | 0 / 0 |
| Prior draws of 256 that fail, `sma` / with signal | 0 / 0 | 4 / 13 | 47 / 64 |
| Standard slices that are smooth, `sma` / with signal | 6 of 6 / 6 of 6 | 0 of 6 / 0 of 6 | 0 of 6 / 0 of 6 |
| Largest step found between models inside the prior, with signal (log likelihood) | none above 0.01 | 0.035 | 0.38 |

**How much it matters.**

- *The steps* are small. Slices that move every parameter through its prior are classed smooth for both meshes,
  because with a signal the likelihood changes by up to 530 along them. Nested sampling should not notice steps of 0.4 or less;
  no search was run to confirm it. A gradient does not see them at all, so a method that relies on gradients may.
- *The failed draws* are rejected by a search, which draws again (the analysis turns the error into a rejected model).
  For Delaunay that is a fifth to a quarter of the prior, so part of the prior is silently removed.

## Plan, written before the runs

**Question.** Is each likelihood repeatable, finite across its priors and smooth? A search assumes all three. The
imaging versions were checked in [adaptation_imaging_properties.md](adaptation_imaging_properties.md) (rectangular,
Delaunay) and [adaptation_mge_properties.md](adaptation_mge_properties.md) (Gaussian light, "MGE"). None of the
interferometer ones has been.

**Method.** The standard property checks (`scripts/misc/hazards/`), through a new `--properties` flag, on `sma`
(190 visibilities), on CPU in double precision, with library `main` of 2026-12-28. Each likelihood is run the way that
was designated as fastest on CPU: JAX with a dense NUFFT for the MGE, and numba with the sparse operator for the other
two, at the standard size (1225 rectangular pixels, 1280 Delaunay vertices) with the solver memo off. The six slices of the
standard check, plus six more that move every parameter in proportion to its prior width (`--prior-width-slices`).

**Where.** Lens, shear and (MGE) source light:

- *Ordinary point (decides)*: the simulated model with each of these moved by 0.2 prior widths times a normal draw,
  seed 0. For the MGE seed 1 decides as well, because one point misled us for several galaxies on imaging.
- *Exact truth (reported)*: the simulated model.

The mesh and regularization parameters have no truth. They stay at the medians of their priors.

**Decision rule,** for each likelihood:

- **Yes:** at every deciding point, the same model never changes by more than 1e-6 in log likelihood, none of 256 prior
  draws fails numerically, and all twelve slices are `smooth` or `below_rounding`.
- **No:** any one of the three is broken. A slice breaks it when it is `broken`, `jump`, `rough`, `spike`, `kink` or
  `flat`.
- **Unclear:** anything else.

1e-6 is this experiment's limit. The agreed one covers weak lensing and point sources only, so the tool itself will
say `inconclusive`. The twelve slices and the second MGE point make the rule stricter than the cards'.

**If a slice is not smooth,** the largest step in it is narrowed to two models about 1e-9 apart, and what differs
between those two is listed: triangles, image-to-source weights, rays per pixel, the regularization matrix, which source
pixels the solver holds at zero, and each term of the evidence. The imaging causes are guesses here: this
likelihood has one ray per image pixel, no blurring and far less data. The size of each step in log likelihood is
reported, because a step far below 1 does not matter to nested sampling. A slice can fail by its shape and still
be harmless.

**Predictions.** All three repeatable and finite. MGE: sharp bends from the narrowest source Gaussians (0.0001 arcsec),
no steps. Delaunay: steps from flipped edges. Rectangular: steps from rays that swap order, of at most about 0.1.

**Not covered.** ALMA-size datasets, GPU, the JAX versions of the two pixelized likelihoods, the memo switched on, and
the RTU mesh. The priors on the lens are narrow and centred on the truth, so "finite across the priors" is a weaker
statement than for a first fit.

**Stop** after one run of each likelihood at each point and the search for causes, or about 30 minutes of running for each
likelihood.

## Follow-ups, planned at 11:20 UTC, before their runs

Known by then: the first MGE point passes the standard checks, and the rectangular likelihood fails at its first point (four
prior draws fail numerically and no slice is smooth). Nothing else had been run.

**1. The `sma` data contain no signal.** The simulated source has a total signal-to-noise of 0.33 over the 190
visibilities, because the noise is 1000 per visibility. Over 256 prior draws the MGE log likelihood spans only 1.3. A
pass on `sma` therefore says little: a likelihood that ignores its model is smooth. The `alma` data have a total
signal-to-noise of 126, but one million visibilities.

So the same checks are run again on `sma` with only the noise changed, to 2.6 per visibility, which gives a
signal-to-noise of 126 too (`scripts/misc/hazards/interferometer_noise.py`). Same baselines, noise draws, points and rule.
**This also decides:** a likelihood that passes on `sma` and fails here gets **no**. Prediction: the MGE then shows
bends from its narrow Gaussians, and the steps of the other two grow in log likelihood.

**2. The prior-width slices do not work for the two pixelized likelihoods.** Their regularization coefficients have a
log-uniform prior from 1e-6 to 1e6. A step proportional to that width makes a coefficient negative, which the library
refuses. That is a fault of the slice, not of the likelihood, so these six slices are ignored there and the six
standard ones decide. For the MGE all twelve count, as planned.

**3. Why do prior draws fail numerically?** Suspected cause: `sma` gives 380 numbers for 1225 source pixels, so with a very
small regularization coefficient the matrix to be solved is singular. This was seen on imaging when the 1e-8 added to
the matrix was removed (PyAutoArray#792); interferometer data were not tested then. **Yes** if every draw that fails has
a coefficient below 1e-3, its regularized curvature matrix has a smallest eigenvalue below the rounding error of its
largest (1e-16 times the number of pixels), and the same draws all succeed with `jitter=1e-8` put back.
**No** if a draw fails at coefficients above 1e-3. **Unclear** otherwise.

**4. The steps** of the pixelized likelihoods are narrowed and compared as planned, with
`scripts/misc/hazards/interferometer_pairs.py`: the most irregular interval of each standard slice.

The MGE runs use batches of 8 models instead of 32, because 32 take 6 GB here. An attempt before these
runs failed because the optional package `nufftax` was not installed, and measured nothing.

**5. Steps the check cannot see in the MGE (planned 11:47 UTC, after its first three runs passed).** The check compares an
irregularity with the range of its slice, so with a signal it misses anything below about 0.03 in log likelihood. The
step hunt (`--step-hunt`) is run on the `sma` data with a signal, first ordinary point: source centre, source
ellipticity and shear, each walked over one prior width either side. A step is 0.01 or more inside 1e-5
prior widths, as on imaging. **A step here turns the MGE answer into no.** Prediction: none.

## Second follow-ups, planned 12:16 UTC, before their runs

Known by then, on `sma` as shipped, first ordinary point: the rectangular and the Delaunay likelihood each repeat exactly
and each fail the other two checks, so both are **no** by the rule. What follows says why, and how much it matters.

**6. Slices that stay inside the prior.** The two largest irregularities of the rectangular slices (0.5 and 0.7) sit where the
slice carries the mesh weight floor through zero, below its prior limit of 1e-5. No search goes there. So the pixelized
likelihoods get six more slices that move each parameter through its prior (`--prior-place-slices`): a log-uniform
parameter moves in its logarithm and none leaves its limits. They reach up to 0.12 standard deviations of the prior,
wide, and 0.0012, narrow, on the data without and with a signal. **These say whether the "not smooth" holds
for models a search can draw:** yes if any of the twelve is not `smooth` or `below_rounding`. Each irregular interval is then
narrowed. Prediction: still steps, much smaller than 0.5 without a signal.

**7. Why does Delaunay fail in 47 of 256 prior draws, against 4 for rectangular?** The suspected cause of follow-up 3 is
right for rectangular (all four have both coefficients below 1e-4, and all four succeed with the 1e-8). It cannot
be the whole story for Delaunay: some draws fail with coefficients of 1e5 and 0.5. The library squares each
coefficient twice, so these two give smoothing that differs by 1e21, more than double precision can hold in one matrix.
But rectangular draws have the same range. New suspect: the split scheme (`AdaptSplit`), whose cross terms tie weakly
smoothed pixels to strongly smoothed ones, where the neighbour scheme (`Adapt`) of the rectangular mesh keeps a matrix
that survives rounding. Test: the 47 failing draws and 20 passing ones, each also with the 1e-8 back, with `Adapt` on the
same Delaunay mesh, and with the coefficients no more than 1000 apart.

- **The split scheme with far-apart coefficients is the cause** if, of the failing draws whose coefficients are over 1000 apart, at
  least 90% succeed with `Adapt` and at least 90% succeed once they are 1000 apart.
- **No** if fewer than half do in either. **Unclear** between.
- PyAutoArray#792, which removed the 1e-8 two days ago, made this worse if draws that fail succeed with it back.

**8. What the steps are (planned 12:37 UTC).** A first look narrowed the slices of follow-up 6 but lost several steps on the way:
its search could not see a step in the first or last part of an interval, a fault it shares with
`step_hunt.excess`. It is repeated without that fault. The steps it did find in the rectangular likelihood
were not rays swapping order. Eight image-to-source links appear or vanish with a weight of about 1e-9, no
other weight changes, and the whole step is in the regularization matrix.

Suspect: how `Adapt` counts rays since PyAutoArray#802, merged today. A mesh pixel's signal is the *weighted mean* of
its rays, so a pixel gets its first ray's full signal however faintly that ray touches it. Before #802 the sum of the
weighted signal was divided by the *number* of rays, which starts from zero smoothly, but steps when a second ray arrives.
Test: the same two models with whole counts.

- **The first touch is the cause** if, at every rectangular step above 0.001 found within the prior, a source pixel is touched
  for the first or last time, and whole counts bring the step below 1% of its size. **No** if any step above 0.001 keeps more than
  half its size. **Unclear** between.
- Whole counts have steps of their own. The same slices are walked with them, to compare the largest step.

## Results

Records are in `results/misc/hazards/interferometer_properties/`.

**MGE.** Two ordinary points and the truth, each without and with a signal. The largest change on repeating is 4e-12, all 256
draws are finite each time, and all twelve slices are smooth each time. The eight models at the prior limits are rejected by
the model itself, because their ellipticity reaches 1. The step hunt walked the shear, source centre and source
ellipticity (changes of 12, 1.3 and 116 in log likelihood) and found no step. The predicted bends did not appear.
It was run again after `step_hunt.excess` was repaired (it could not see a step in the first or last interval of a part), and
again found none: at most 7e-9 is left. So were the imaging and several-galaxy hunts of
[adaptation_mge_properties.md](adaptation_mge_properties.md), at the same points, with the same answer. Records:
`results/misc/hazards/step_hunt_repeated/`. The point-source and cluster hunts were not repeated.

**Rectangular and Delaunay at the exact truth.** Rectangular at the truth on `sma` behaves as at the ordinary point: 4 of 256 fail
and no slice is smooth.
Delaunay at the truth was not run, for lack of time.

**Follow-up 3, why draws fail.** *Yes for rectangular.* Every failing draw (4 on `sma`, 13 with a signal) has at least one
coefficient below 1e-3, in fact below 3e-4, a smallest eigenvalue that is only rounding error, and succeeds with the 1e-8 back.
*No for Delaunay*: draws fail with coefficients as large as 5e5 and 0.5.

**Follow-up 7, why Delaunay fails more.** *Yes: the split scheme with far-apart coefficients.* On `sma`:

| Failing Delaunay draws | Number | Succeed with `Adapt` | Succeed at most 1000 apart | Succeed with the 1e-8 back |
|---|---|---|---|---|
| Coefficients over 1000 apart | 37 | 36 | 37 | 8 |
| Closer than that (all below 1e-3) | 10 | 1 | 0 | 10 |

In all 37 the inner coefficient is the larger one. The ten others fail for the rectangular reason. So PyAutoArray#792
made this worse for 18 of the 47, but 29 would fail with the 1e-8 as well. Putting it back is not a clean fix: on some
draws that succeed today it changes the log likelihood by about 2000, because at such coefficients it is larger
than the regularization itself.

With a signal the answer is the same: of the 38 failing draws more than 1000 apart, 36 succeed with `Adapt`, 37 at 1000 apart and
10 with the 1e-8. The other 26 all succeed with the 1e-8. The failing draws are not good fits: brought to 1000 apart, the
best of them has a log likelihood of about -1500, where the best of the 256 draws has -972. Each draw also has its own
random lens, so this does not show that no good model is lost.

**Follow-up 4, `sma` as shipped.** The irregularities are far too small to matter: at most 4e-4 (rectangular, inside the prior)
and 0.009 (Delaunay) in log likelihood. Two rectangular slices reach 0.5 and 0.7, where they leave the prior (follow-up 6).
The paired models recorded for these runs (`steps/rect_pairs.json`, `steps/del_pairs.json`) come from the first version of
the search, which could lose a step, so they are not used here.

**Follow-up 6, slices inside the prior.** *All 24 are smooth*, six per mesh and dataset. So by this
test the "not smooth" does not hold for models a search can draw. The steps are still there, but small beside the changes along
these slices. The standard slices fail because some leave the prior and most barely change the likelihood, so that a tiny step is a
large share. With a signal the largest irregularity is
0.07 for rectangular and 0.39 for Delaunay, along slices that change by 160 to 530. On `sma` as shipped
it is 0.008 and 0.004. In the standard slices with a signal, the
two largest rectangular irregularities (74 and 172) are again where the weight floor crosses zero, outside the prior.
The likelihood is very steep there but has no step: the change shrinks with the interval.

**Follow-up 8, what the steps are,** with a signal. Each row is two models about 1e-9 apart.

| Likelihood | What changes between the two models | Step in log likelihood |
|---|---|---|
| Delaunay, 11 of 12 slices | An edge flips (two triangles), which reweights 1 to 7 image pixels and changes the smoothing | 0.0009 to 0.38 |
| Delaunay, 1 slice | A cross point of the split smoothing enters or leaves the mesh; no triangle changes | 0.08 |
| Rectangular, 3 slices inside the prior | A source pixel is touched for the first or last time, by a weight of about 1e-9 | 0.009 to 0.035 |
| Rectangular, narrow slices | Two rays swap order, which reweights 1 or 2 image pixels | 0.001 to 0.004 |

*The first touch is not the whole cause (no, by the rule).* It is behind the three largest rectangular steps inside the prior, and
whole ray counts bring those down to 10% to 16% of their size, not below 1%. The smaller steps above 0.001 are rays that
swap order and do not change at all with whole counts.

*Going back to whole counts would be worse.* Walked again with them, the same slices have steps of up to 0.9, against 0.035
now. So PyAutoArray#802 helped on these six slices.

## What was not tested

- More than one ordinary point for the two meshes, or two for the MGE. Delaunay at the exact truth was not run.
- One small dataset. The with-signal data are not a real instrument.
- ALMA, GPU, the JAX versions of the two meshes, the solver memo and the RTU mesh.
- Whether a search gives a different answer because of the failed draws.
- The imaging checks found no failed draws for the same meshes, but they ran before PyAutoArray#792. That may no longer hold.

## After `sma` got its new noise

The gradient check was repeated on the new `sma`, on a CPU (`gradients_new_noise/`):

- **MGE:** still fails at the prior medians, but the finite differences now settle within 0.08% to 0.13% of the gradient.
  With the old noise they differed by up to 74%. It passes at an ordinary point about 1% away.
- **Rectangular mesh:** fails at both points, because no step size settles. That agrees with the small jumps found above.
- **Delaunay and datacube** gradients were not repeated: another investigation is working on Delaunay gradients.
- **Still to do on RAL and the A100:** every committed `sma` timing row, parity witness and gradient record is from the old
  noise.
