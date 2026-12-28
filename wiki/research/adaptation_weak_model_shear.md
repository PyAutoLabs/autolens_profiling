# Can the model shear of the weak-lensing likelihood be made faster on JAX CPU?

From `pyauto-brain adaptation suggest`: `speed-weak-isothermal-cpu-model-shear`. The likelihood compares an
isothermal lens with 1,500 galaxy shapes. No earlier experiment has tried it.

## Plan, written before the deciding runs

**The breakdown, measured again** on today's `main`, one core of this container: the model shear is 92 of 116
microseconds. A look at the compiled program finds two avoidable costs.

1. **Cosmological distances, about 35 microseconds.** The deflection angles are scaled by a ratio of distances
   between the two planes. JAX integrates each distance over 8,193 redshifts inside the compiled call, every time,
   although the redshifts are fixed numbers. XLA would normally work that out once, but `autonerves` switches off
   its constant folding to make compilation fast. The NumPy path already stores the distance.
2. **The Hessian is made one galaxy at a time.** `jax.jacfwd` of a single-point deflection is mapped over the
   catalogue, which leaves many small copies that XLA does not remove.

**Change,** in PyAutoGalaxy, JAX only. (1) The distance is the stored NumPy number if the redshifts and the
cosmology are plain numbers, and is still integrated in JAX if any is traced. (2) The deflection angles of the whole
catalogue are linearized once and applied to the y and x directions. Both are exact.

**Pilot,** four draws, seed 1, not reused: 54% off one model and 13% off 32 models at once. The second is smaller
because 32 models share one distance.

**Experiment.** The whole likelihood, old and new on every draw, the order swapped every draw. A draw's time is the
median of 200 calls in a row, because one call is so short. Draws are from the central 20% of each prior. Both are
compiled first. One core, 64-bit, the XLA flags of the RAL CPU rows.

- **Deciding:** one model (`vector`), and 32 models at once (`batch`), which is what a sampler sends. 40 draws each,
  seed 8300.
- **Checks,** 20 draws each, seed 8400: value and gradient; an elliptical NFW lens, one model and `batch`; and the
  imaging Gaussian-light likelihood on `hst`, which uses the distance only.
- **Not a check, to explain the result:** each part of the change alone, on both deciding calls.

**Decision rule,** on the median over draws of the whole-call saving:

- **Yes:** both deciding calls at least 10% faster, the 95% interval of each median above 3%, no check more than 3%
  slower, and every log likelihood and gradient within 1 part in 10^9. (The committed tolerance is 1 part in 10^4.)
- **No:** either deciding call under 3% faster or slower, or a value outside that.
- **Unclear:** anything else.

A check over the 3% limit is repeated once with 40 new draws (seed 8500), and the repeat decides.

**Noise and stop.** As in [the Gaussian-light experiment](adaptation_mge_mapping_matrix.md): other work runs on the
other cores, so only the pairs are evidence. Stop when the rows are done or after 30 minutes of running.

## Result: yes

Run on 2026-12-28 between 11:38 and 11:43 UTC, with other work on the other cores. Times are for one call.

| Call | Draws | Old | New | Median saving | 95% interval |
|---|---:|---:|---:|---:|---:|
| Isothermal, one model (deciding) | 40 | 0.100 ms | 0.049 ms | **51.3%** | 50.9 to 51.9% |
| Isothermal, 32 models at once (deciding) | 40 | 2.90 ms | 2.47 ms | **14.3%** | 13.9 to 14.7% |
| Isothermal, value and gradient | 20 | 0.77 ms | 0.59 ms | 22.7% | 21.9 to 23.7% |
| NFW, one model | 20 | 1.86 ms | 1.68 ms | 10.2% | 9.3 to 10.5% |
| NFW, 32 models at once | 20 | 81.8 ms | 53.6 ms | 34.1% | 32.3 to 34.6% |
| Imaging Gaussian light, `hst` | 20 | 25.8 ms | 26.0 ms | 0.1% | -2.2 to 2.7% |

Both deciding calls pass 10% with intervals above 3%, and no check is slower than the limit. Log likelihoods agree
to 6 parts in 10^15 and gradients to 2 parts in 10^14 of their largest component. By the rule the outcome is **yes**.

**Each part alone,** isothermal, 20 draws:

| Part | One model | 32 models at once |
|---|---:|---:|
| Distances only | 36.0% | 1.7% |
| Hessian only | 13.9% | 10.7% |

The distances matter for one model at a time and almost vanish in a batch, where the models share them. The Hessian
matters in both.

**Repeated on the committed code.** After the runs above, the library change had small edits: which cosmological
parameters are tested for being plain numbers, a data type and comments. Both deciding calls were therefore run
again, 40 new draws, seed 8600: 50.8% (49.9 to 52.6%) and 12.5% (11.4 to 13.6%). The rule and the outcome are the
same. The rows in the first table were not repeated.

**How much this matters.** The saving is large in percent and small in time: 0.05 ms for one model and 0.01 ms per
model in a batch of 32. A sampler's own overhead per model may well be larger, and that was not measured. The NFW
lens saves more, 0.9 ms per model in a batch. The distances are also computed in other likelihoods with a lens and a
source, but there they are a tiny part of the call, as the imaging row shows.

**Library change.** Branch `adaptation/concrete-cosmology-distances` of PyAutoGalaxy, with tests, saved here as
`results/misc/likelihood_breakdown/weak_model_shear/weak_model_shear.patch`. JAX only: the NumPy values are unchanged.
A model with a free redshift or a free cosmological parameter still integrates in JAX and gains only from the Hessian.

**What this does not cover.** GPUs, RAL's CPUs, 32-bit runs, lenses with more than two planes, and other users of the
JAX Hessian, such as magnifications of point sources, which take the same new path but were not timed.

Script: `scripts/misc/likelihood_breakdown/weak_model_shear.py`. Results:
`results/misc/likelihood_breakdown/weak_model_shear/`.
