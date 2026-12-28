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
