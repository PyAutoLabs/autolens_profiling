# Are the image-plane point source and the cluster likelihoods repeatable, finite and smooth?

Three cards from `pyauto-brain adaptation suggest`: `check-point-source-image-image-plane`,
`check-cluster-source-plane` and `check-cluster-image-plane`, worked in the shift of 2026-12-27. The plan
below was committed before any of them was checked.

## Answer

| Likelihood | Repeatable | Finite in 256 prior draws | Smooth | By the rule |
|---|---|---|---|---|
| Point source, image plane (triangle solver) | yes | yes | no, steps up to 0.16 | **no** |
| Cluster, source plane | yes | yes | yes, at two points | **yes** |
| Cluster, image plane (certified solver) | yes | yes | yes, at two points | **yes** |

The solver makes the difference. With the certified solver the point source has no solver steps, only one cliff
where images really disappear. With the triangle solver the cluster has steps of about 100.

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

## Result: the triangle solver is not smooth, the certified solver is

Run 11:33 to 11:47 UTC. Records: `results/misc/hazards/point_and_cluster_properties/`.

| Likelihood and solver | Decides | Repeats within | Prior draws that failed | Slices that are not smooth | Steps found (places followed) | Largest step |
|---|---|---:|---:|---|---:|---:|
| Point source, triangle | yes | 0 | 0 of 256 | 12 of 12 | 14 (15) | 0.16 |
| Point source, certified | | 0 | 0 of 256 | 1 of 12 | 0 (15) | below 1e-10 |
| Cluster source plane | yes | 4e-11 | 0 of 256 | none | 0 (33) | below 1e-9 |
| Cluster image plane, certified | yes | 4e-11 | 0 of 256 | none | 0 (33) | below 1e-9 |
| Cluster image plane, triangle | | 0 | 0 of 256 | 5 jumps, 2 flat, 5 unresolved | 30 (33) | 120 |

By the rule:

- **Point source, image plane: no.** The steps are 0.01 to 0.16 in the hunt. That hardly matters to nested
  sampling, and rules out gradients.
- **Cluster, source plane: yes.**
- **Cluster, image plane: yes,** with the certified solver it uses since 2026-12-06.

**The triangle solver was much worse for the cluster than was recorded.** Its likelihood there is flat, with
steps of 93 to 120. It is known to lose one of five images. Its log likelihood is -151,000 where the certified
solver gives 3, so one observed image is probably paired with a model image far away. Every 0.001 arcsec move of
that image then costs about 100. That pairing was not looked at directly.

## The one large step is real lensing

Both solvers give the point source a step of 580 at the same place, 1.5 prior widths from the test point. There
the source crosses the caustic: two images of magnification 17,600 merge and vanish, and only two model
images are left for the four observed ones. No solver can remove it. A sampler sees a cliff there.

Just before the crossing, within 6e-7 along the slice, the log likelihood is NaN with the certified solver. **This is
deliberate, not a bug** (corrected the same evening). The solver cannot prove it has every image there and raises its flag,
its fallback flags too, and a flagged solve gives NaN so that the search draws again. None of the 256 prior draws hit so thin
a strip. Script: `scripts/misc/hazards/point_source_image_loss.py`.

## A finer triangle grid removes the steps for much less than the certified solver

Run after the shift, 19:55 to 20:00 UTC, because the choice of solver depends on its cost. No rule was written beforehand.
One change to the triangle solver: `pixel_scale_precision`, 0.001 arcsec in this cell.

| Solver | Largest step | One call | Per call, batch of 3 | Log likelihood at the prior medians |
|---|---:|---:|---:|---:|
| Triangle, 0.001 (now) | 0.16 | 2.3 ms | 2.6 ms | 7.1966 |
| Triangle, 1e-4 | 0.023 | 2.5 ms | 3.0 ms | 7.2214 |
| Triangle, 1e-5 | 0.002 | 2.8 to 3.4 ms | 3.2 ms | 7.2227 |
| Certified | none | 17 to 18 ms | 22 ms | 7.2228 |

- The certified solver costs 7 to 8 times the present one here. The stored A100 rows say 3 times (0.076 against 0.025 ms
  per call, batches of 64). The stored RAL CPU rows say 17 times, but they ran under different machine loads.
- So a precision of 1e-5 gives the smoothness for about 25 % more time per batched call. The certified solver's other
  promise, that no image is missed, is not matched by it. On the cluster the triangle solver does miss an image.
- Steps are the largest of the step hunt, one parameter at a time around one model. Timings: one core of a cloud machine,
  two runs each, other jobs running on other cores. Not tried on a GPU or on a harder lens.
- To repeat: change `pixel_scale_precision` in `likelihood_runtime_solved.py` (`--properties --step-hunt`) and
  `likelihood_runtime.py`. The hunts are `point_triangle_1e-4_step_hunt.json` and `point_triangle_1e-5_step_hunt.json`.

## Second point, planned before its runs

**Why.** Every "yes" here and in the MGE note rests on one ordinary point.

**Method.** The checks and the prior-width slices again at a second ordinary point (`--point-seed=1`), for the
five likelihoods that passed: the three MGE ones and the two cluster ones. No step hunt.

**Rule.** The answer stays yes if all twelve slices are again `smooth` or `below_rounding`. If any is not, the
answer becomes **no**, with "at some ordinary points" added.

**Stop** after these five runs.

## The second point agrees for the clusters

Run 11:49 to 11:57 UTC. Both cluster likelihoods are smooth in all twelve slices again, so both stay **yes**. The
MGE results are in [adaptation_mge_properties.md](adaptation_mge_properties.md): one of the three changed to no.
