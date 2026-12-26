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
0.3 to 0.5 higher than right beside it, on both sides. Only the lens centre matters: moving it by 1e-10 from
exactly (0, 0) changes the log likelihood by 0.1 to 0.4, and no other parameter does. No ray moves by more
than 1e-6. But a lens exactly at the centre gives 12 source coordinates that are equal, the mesh is placed by
ranking those coordinates, and breaking the ties moves the mesh by up to 0.002. The library documents this
step (`create_transforms_rank`, PyAutoArray#781). A search would never draw that model, so this point says
too little about the rectangular likelihood.

## Follow-up, planned before its runs

**Change.** The same checks at a model near the truth, with each lens parameter moved by about 0.003 prior
widths (seed 0) to break the symmetry. The result above stands.

**Rule.** The same. If the rectangular slices are then smooth, the answer is "no, but only at symmetric
models". Report the size of any step in log likelihood, because a step far below 1 does not affect nested
sampling but does affect a sampler that uses gradients.

## What the Delaunay steps are

The four largest steps of the wide slices were narrowed to models 2e-9 apart. The log evidence still jumps
there, by 0.9 to 2.6. Each time, two of 1,029 triangles change: one edge of the triangulation flips. That
moves the weights of 16 to 38 image pixels at once, and most of the jump is in chi-squared.

## Delaunay natural neighbour, planned before its run

`check-imaging-delaunay-nn`, chosen because of the result above. Its weights blend neighbouring source
pixels, so an edge flip should not make them jump. **Prediction:** no step above 0.1 in log evidence.
Same checks, same rule, near the truth (seed 0), through `--mesh-class delaunay_nn`.

## Near the truth: still not smooth, for both

Repeatability, the prior draws and the prior limits gave the same result as at the truth. "Steps" are
changes over 0.01 beyond the local trend, in a slice of 41 models whose parameters are 1e-5 apart.

| Likelihood | Slices | Steps per narrow slice | Largest | Largest single step in the wide slices |
|---|---|---:|---:|---:|
| Rectangular | 6 rough | 18 to 30 | 0.34 | 0.3 |
| Delaunay | 4 jumps, 2 spikes | 6 to 13 | 0.09 | 2.6 |

So the rectangular prediction was wrong: it is rough everywhere tried, with many small steps, and the
symmetry only added one more. The library says why (`rectangular.py`): the mesh is placed by the rank of each
source coordinate, so it steps whenever two rays swap order.

## Rectangular kernel mesh, planned before its run

The library has a version of the same mesh that replaces the ranks with a smooth function
(`RectangularRTUAdaptImage`). It is slower on CPU, so ranks are the default. **Prediction:** no step above 0.01.
Same checks and rule, near the truth, through `--rect-mesh rtu`. Stop it if it has not finished by 17:06 UTC.

**Not finished.** The run was still going at 17:06, after 27 minutes, and was stopped as planned. It left no
result, so whether the kernel mesh is smooth on CPU is still open.

## Delaunay natural neighbour: not smooth, but from one fault

Repeatable and finite, as before. All six slices hold a step: four of about 0.43, one of 0.15 and one of 0.04. So the
prediction was wrong. At an edge flip no image pixel changes its weights and chi-squared is continuous, as
expected. The whole step is in the regularization matrix.

**Why.** Split regularization puts a cross around each source pixel, with arms set by the pixel's area. The
library takes a third of the triangles around it (`barycentric_dual_area_from`), and that jumps when an edge
flips. The area of the pixel's Voronoi cell does not. A trial at the four steps, with only that swapped,
brought them to 0, 0, 0 and 2e-5.

**What was known.** JAX gradients on HST were already known to be unreliable for Delaunay, natural neighbour
and the ranked rectangular mesh, and edge flips to coincide with the jumps (RAL, November 2026). That work
did not separate the natural-neighbour cause from the Delaunay one.

## Voronoi areas, planned before the run

**Question.** With Voronoi areas in the split regularization, is the natural-neighbour likelihood smooth?
Same point, checks and rule. **Yes** only if all six slices are `smooth` or `below_rounding`.
Script: `scripts/misc/hazards/delaunay_nn_voronoi_areas.py`.

This changes the regularization, so it changes the evidence. A "yes" is a case for a human to consider, not
for a library change now.

## Voronoi areas: much smoother, but still a no

| Natural neighbour, near the truth | Triangle areas (library) | Voronoi areas |
|---|---|---|
| Three narrow slices (1e-5 apart) | 3 jumps | **3 smooth** |
| Three wide slices (1e-3 apart) | 3 spikes | 2 jumps, 1 spike |
| Largest single step found | 0.43 | 0.42 |
| Median roughness in a narrow slice | 4e-6 to 3e-3 | 5e-7 to 1e-5 |

By the rule the answer is **no**, because the wide slices still hold a few steps. They have another cause. At
the four largest left (0.42, 0.09, 0.07 and one that was not a step) no triangle changes. In one, a single
image pixel crosses the outer edge of the mesh and goes from three weights to one, because outside the mesh the
library uses the nearest vertex. The others change 8 or 9 entries of the regularization matrix and no image
pixel, which fits a point of one cross doing the same. That was not checked directly.

**So natural neighbour is not rough by nature.** Two choices make it so: the area used for the crosses, and
what happens at the edge of the mesh. The first is a small change. Points to settle before making it:

- It changes the evidence, because the regularization changes. No fit was compared here.
- The library had an option for Voronoi areas until February 2026 (`f60bb2fa`), and cells at the edge of the
  mesh can be very large. In this formula six of 530 were negative, and their size was used.
- JAX was not run. Its gradients are what would gain most.

The ordinary Delaunay mesh would gain little: most of its steps are in chi-squared, from the image pixels.
