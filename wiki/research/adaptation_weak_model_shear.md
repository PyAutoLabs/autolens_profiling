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
