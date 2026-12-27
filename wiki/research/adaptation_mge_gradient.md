# Where does the gradient of the imaging Gaussian-light likelihood spend its time on JAX CPU?

Question `speed-imaging-mge-cpu-gradient-cost`. After the
[PSF blur change](adaptation_psf_image_fft.md), the JWST call takes 76 ms and the call with its gradient
560 ms. The plan below was committed after pilots and before the deciding runs.

## Plan, written before the deciding runs

**Not answered before.** The committed RAL rows (`results/imaging/mge/jwst/jax_cpu_dense_fp64/`) say how
much the gradient costs, not where. They call the likelihood with every Gaussian's own inputs, which hides
the cause found here. A PyAutoMind task on gradient cost covers four other likelihoods.

**What the pilot profile shows.** The 20 Gaussians of a galaxy share a centre and a shape, so they share
one elliptical radius per sub-pixel. The library computes it again for every Gaussian. In the plain call
XLA merges the copies. In the backward pass each copy receives different numbers, so nothing merges, and
JAX goes back through the same coordinate transform 40 times over two grids. That is most of the backward
pass. The solve is small.

**Change,** in PyAutoGalaxy's `LightProfileLinearObjFuncList`: compute the shared radius once per galaxy
under JAX. The NumPy code already does this. Under JAX the Gaussians are grouped when they hold the same
traced parameter, because traced values cannot be compared.

**Pilot,** at the prior medians of `jwst` on a busy core: 1432 ms to 556 ms, and temporary memory from 425 MB
to 219 MB.

**Known miss, found in the pilot.** At seven random points the gradients agree to 7 parts in 10^16. At the
exact prior medians, where every galaxy is perfectly round, they differ by 3.9 parts in 10^9, outside the
tolerance below. Only the first shape component of each galaxy differs. There the shape's derivative
divides by almost zero, which magnifies rounding. The old code differs from itself there by 4 parts in
10^10 to 7 parts in 10^10 when only the compiler settings change. The point gets its own row and the note
must report it whatever the outcome.

**Forward mode** was not timed: the positive-only solver defines a backward rule only, so JAX refuses.

**Control.** The timing script keeps a copy of the old code. For `euclid` it gives JAX the same program as
the unchanged library, except that the library lists one grid three times among its constants.

**Experiment.** Old and new on every draw, the order swapped every draw, both compiled first, both on top
of the PSF blur change. Draws are from the central 20% of each prior. One core, 64-bit, with other agents'
jobs held back.

- **Deciding:** `jwst`, value and gradient from one vector as a search calls it, 20 draws, seed 7000.
- **Must not be more than 3% slower:** the plain `jwst` likelihood, 20 draws, seed 7000; the gradient on
  `hst` and `euclid`, 12 draws, seed 7100; four `hst` models at once under `vmap`, 12 draws, seed 7100; and the
  `jwst` gradient when every Gaussian has its own inputs, 12 draws, seed 7100. The last one shares nothing,
  so it is where the change could only cost time.
- **Not timed:** the prior-median point, and a profile of both versions.

**Decision rule,** on the median over draws of the whole-call saving.

- **Yes:** the deciding call at least 10% faster, no other row more than 3% slower, log likelihoods within
  1 part in 10^9, and gradients on every draw within 1 part in 10^9 of their largest component.
- **No:** the deciding call less than 3% faster, or a draw outside either tolerance.
- **Unclear:** anything else.

**Noise.** A fixed factorisation is timed before every call. A run where its 90th percentile is more than
1.3 times its 10th does not count and is repeated on new draws (seed + 10), at most twice. A row more than
3% slower is repeated once in the same way with 24 draws, and the repeat decides.

**Stop** when the runs above are done, or after 30 minutes of running. This is a shared cloud container, so
the times only compare the two versions. They are not reference speeds.
