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

## Result: yes

Run on 2026-12-27 in three quiet windows, about 6 minutes of running.

| Call | Draws | Old | New | Median saving | Slowest draw |
|---|---:|---:|---:|---:|---:|
| `jwst`, value and gradient (deciding) | 20 | 624 ms | 238 ms | **62.1%** | 59.0% faster |
| `hst`, value and gradient | 12 | 218 ms | 79 ms | 63.1% | 61.5% faster |
| `euclid`, value and gradient | 12 | 58 ms | 17 ms | 70.0% | 66.2% faster |
| `jwst`, plain likelihood | 20 | 82 ms | 82 ms | 0.2% | 5.3% slower |
| `jwst`, gradient, nothing shared | 12 | 754 ms | 760 ms | 0.8% | 3.3% slower |
| `hst`, gradient of four models under `vmap` | 12 | - | - | no counted run | - |

On every draw the log likelihoods are identical and the gradients agree to 1 part in 10^15 of their largest
component. The gradient's temporary memory on `jwst` falls from 425 MB to 219 MB.

**Two things to know before using this.**

- **The gradient misses the tolerance at one special point.** At the exact prior medians, where every
  galaxy is perfectly round, old and new differ by 3.9 parts in 10^9. The limit was 1 part in 10^9. The rule
  covered the draws, so this does not change the outcome. The old code differs from itself there by 4 parts
  in 10^10 under another compiler setting. Which version is closer to the truth is not known.
- **The `vmap` check has no counted run.** It failed the noise limit three times (1.52, 1.34 and 1.39,
  against 1.3). All three showed a saving of 59% to 60%.

The deciding row also failed the noise limit twice (1.32 and 1.41) before the run in the table (1.25). The
two discarded runs both gave 62%. All five discarded runs are kept beside the results.

**Where the time went.** From the profiler, `jwst`, milliseconds per call:

| Part | Old | New |
|---|---:|---:|
| Forward pass | 175 | 183 |
| Backward pass: padding, sums, splits, divisions and sign changes | 449 | 50 |
| Backward pass: Fourier transforms | 26 | 24 |
| Backward pass: everything else | 27 | 26 |

- The removed 400 ms is the repeated backward pass through the shared coordinates, as the pilot suggested.
- All the scatters in the backward pass together take 8 to 9 ms. The solver's loop and factorisations take
  about 1 ms.
- The forward pass takes about twice the plain call. It does more work there, probably because it has to
  keep values for the backward pass. That is now the largest part, and the next place to look.

**Library change.** Branch `adaptation/mge-gradient` of PyAutoGalaxy, with a unit test, saved here as
`results/misc/likelihood_breakdown/mge_gradient/mge_gradient.patch`. It needs no PyAutoArray change, but it
was only measured on top of the PSF blur change. It touches the JAX images of linear light profiles, and so
their gradients. The NumPy path is unchanged.

**What this does not cover.**

- GPUs and RAL's CPUs.
- A caller that gives every Gaussian its own inputs gains nothing. The committed gradient rows
  (`scripts/imaging/mge/gradient_breakdown.py`) do this, so they will not show the change.
- Over-sampled PSF blurs, which keep the old loop.
- Whether a gradient-based search ends sooner. Only the call was timed.

Script: `scripts/misc/likelihood_breakdown/mge_gradient.py`. Results:
`results/misc/likelihood_breakdown/mge_gradient/`.
