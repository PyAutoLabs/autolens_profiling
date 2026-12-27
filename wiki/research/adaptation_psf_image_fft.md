# Can the PSF blur of the Gaussian-light images be made faster on JAX CPU?

Two suggestions from `pyauto-brain adaptation suggest`: `speed-imaging-mge-cpu-blurred-mapping-matrix`
(61% of the JWST call in the breakdown) and its neighbour `speed-imaging-mge-cpu-mapping-matrix` (29%).
The plan below was committed after pilots and before the deciding runs.

## Plan, written before the deciding runs

**Question.** Can the "Blurred mapping matrix" step of the imaging Gaussian-light (MGE) likelihood be made
faster on JAX CPU, without changing the answer?

**What the profile shows.**

- The two rows overlap. The "Blurred mapping matrix" row evaluates every Gaussian again before it blurs
  them, so it includes most of the "Mapping matrix" row. On this machine they take 158 ms and 87 ms, so
  the blur itself is about 71 ms.
- The breakdown gives every Gaussian its own centre and shape as inputs. A search gives JAX one vector, and
  the 20 Gaussians of a galaxy share those numbers, so XLA works out their grid once. The whole JWST call
  is about 160 ms the first way and 110 ms the second.
- Inside the call, the FFTs take about a quarter. Copying pixels into and out of the FFT frame takes about
  a third. Evaluating the Gaussians and averaging their sub-pixels take most of the rest.

**Change,** in PyAutoArray's `Convolver` and `ConvolverState`:

1. A smaller FFT frame. It was the mask plus two kernel widths. One kernel width is enough, because only
   unmasked pixels are read back. JWST goes from 288 x 288 to 256 x 256.
2. One gather puts the image into the frame, in place of two scatters into zeros.
3. One gather reads the result, in place of a roll, a slice and a gather.

The first also reaches every other FFT blur in JAX, and the frame that the NumPy blur fills. The other two
reach only the JAX blur of one image at a time at image resolution, which is what light profiles use.

**Pilot,** six draws per row, seed 1, not reused: 33% off the JWST call as a search makes it, 19% off the
call as the breakdown makes it.

**Control.** The old code is kept in the timing script. For the JWST call it gives JAX exactly the same
program as `origin/main` of PyAutoArray (d446a84b): the two texts have the same SHA-256.

**Experiment.** The whole likelihood, old and new on every draw, the order swapped every draw. Draws are
from the central 20% of each prior. Both are compiled first. One core, 64-bit, with the XLA flags of the
RAL rows that apply to a CPU. The other agents' jobs are held back.

- **Deciding:** `jwst`, 20 draws, seed 6000, called as a search calls it (`vector`) and as the breakdown
  calls it (`instance`).
- **Must not be more than 3% slower,** 12 draws each, seed 6100: `euclid` and `hst`; `jwst` value and
  gradient; `jwst` with four models at once under `vmap`; and the blur of a 400-column mapping matrix on
  `hst`, which pixelized sources use and which gets only the new frame.

**Decision rule,** on the median over draws of the whole-call saving. The likelihood's committed tolerance
is 1 part in 10^4. This plan asks for 1 part in 10^9, and for gradients the same against their largest
component.

- **Yes:** both deciding calls at least 10% faster, no other row more than 3% slower, and every value agrees.
- **No:** either deciding call under 3% faster or slower, or a value outside the tolerance.
- **Unclear:** anything else.

**Noise.** A fixed factorisation is timed before every call. A run where its 90th percentile is more than
1.3 times its 10th does not count and is repeated on new draws (seed + 10), at most twice. A row more than
3% slower is repeated once in the same way with 24 draws, and the repeat decides.

**Stop** when the runs above are done, or after 30 minutes of running. This is one core of a shared 4-core
cloud container, so the times only compare the two versions. They are not reference speeds.

**If yes:** a unit test and a patch for PyAutoArray.

## Result: yes

Run on 2026-12-27, all seven rows in one quiet window of three minutes. Every row counted at the first
attempt. The noise ratio was between 1.05 and 1.25, against a limit of 1.3.

| Call | Draws | Old | New | Median saving | Slowest draw |
|---|---:|---:|---:|---:|---:|
| `jwst`, as a search calls it (deciding) | 20 | 109 ms | 76 ms | **29.3%** | 24.7% faster |
| `jwst`, as the breakdown calls it (deciding) | 20 | 149 ms | 123 ms | **18.3%** | 11.8% faster |
| `hst` | 12 | 39.4 ms | 25.3 ms | 35.0% | 29.2% faster |
| `euclid` | 12 | 8.2 ms | 6.2 ms | 24.7% | 14.5% faster |
| `jwst`, four models under `vmap` | 12 | 447 ms | 347 ms | 22.7% | 21.7% faster |
| `jwst`, value and gradient | 12 | 629 ms | 560 ms | 10.7% | 8.2% faster |
| `hst`, blur of a 400-column mapping matrix only | 12 | 340 ms | 248 ms | 26.2% | 22.1% faster |

Both deciding calls pass 10% and no row is slower. Every log likelihood agrees to 2 parts in 10^15, and
every gradient to 2 parts in 10^15 of its largest component. By the rule the outcome is **yes**.

**The neighbour, `speed-imaging-mge-cpu-mapping-matrix`, is not answered.** Its own work is evaluating the
Gaussians and averaging their sub-pixels, which this change leaves alone. In a pilot of 25 calls, five
other ways to average the sub-pixels changed the whole call from 83 ms to between 82 and 90 ms. None was
worth pursuing, but it was not a deciding run.

**Library change.** Branch `adaptation/psf-image-fft` of PyAutoArray, with unit tests, saved here as
`results/misc/likelihood_breakdown/psf_image_fft/psf_image_fft.patch`. It touches these paths:

- **JAX blur of a light-profile image,** its gradient included: all three parts of the change.
- **JAX blur of a mapping matrix, and of over-sampled images:** the smaller frame only.
- **NumPy blurs:** the smaller frame only. SciPy still does the convolution.
- A blurring image of the wrong length raises an error, because the gather does not check its bounds.

**What this does not cover.**

- One AVX-512 cloud machine and one thread. The saving on RAL's CPUs is not measured.
- GPUs. The frame is smaller there too, but nothing was timed. The gradient of a gather is a scatter, which
  a GPU may handle differently.
- 32-bit (mixed precision) runs. The code path is tested, not timed.
- `ao`, the largest dataset.
- Kernels other than 21 x 21. The frame shrinks by one kernel width, so a wide PSF gains more from it.

Script: `scripts/misc/likelihood_breakdown/psf_image_fft.py`. Results:
`results/misc/likelihood_breakdown/psf_image_fft/`.

## Found on the way

`scripts/imaging/mge/likelihood_breakdown.py` prints and records `linear_gaussians: 0` for a model with 40
linear Gaussians. The committed JWST breakdown has the same zero. The timings are not affected.
