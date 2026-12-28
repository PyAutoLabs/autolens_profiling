# Are the interferometer likelihoods repeatable, finite across their priors and smooth?

Three cards from `pyauto-brain adaptation suggest`: `check-interferometer-mge`, `check-interferometer-delaunay`
and `check-interferometer-rectangular`, worked in the shift of 2026-12-28. The plan below was committed before any of
the three likelihoods was checked.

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
