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
