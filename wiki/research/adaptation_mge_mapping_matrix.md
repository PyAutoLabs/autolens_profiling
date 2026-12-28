# Can the "Mapping matrix" step of the Gaussian-light likelihood be made faster on JAX CPU?

From `pyauto-brain adaptation suggest`: `speed-imaging-mge-cpu-mapping-matrix`. The step evaluates the 40
lens-light Gaussians on the over-sampled grid and averages each pixel's sub-pixels. The neighbouring step, the
PSF blur, is answered in [adaptation_psf_image_fft.md](adaptation_psf_image_fft.md). That note tried five other
ways to average the sub-pixels in a pilot and found nothing.

## Plan, written before the deciding runs

**The breakdown, measured again.** `jwst`, today's `main` of all libraries, one core of this container: the
mapping matrix row is 92 of 128 ms, with the blur row including it. In the call as a search makes it, about 90 ms,
a profile of the compiled program gives:

| Part | ms per call |
|---|---:|
| Evaluating the Gaussians on the over-sampled grid | 27 |
| Adding the sub-pixels to their pixels | 14 |
| Copies made for that | 9 |
| FFTs | 24 |

Evaluating a Gaussian on 175,000 sub-pixels takes 0.24 ms alone, so 40 should take 10 ms, not 50. The rest is
memory traffic: JAX stores the over-sampled image of every Gaussian, 56 MB in all, before it averages any.

**Change,** in PyAutoGalaxy (`LightProfileLinearObjFuncList`), JAX only. The sub-pixel coordinates are rearranged
once into layers, each holding one sub-pixel of every pixel of the same sub-size. The average is then a sum of
four arrays, which JAX works out in one loop with the Gaussian itself, and no over-sampled image is stored. The
five earlier ways all averaged an image that was already stored.

**Pilots,** seeds 1 to 4, not reused: 17 to 20% off the `jwst` call, 5 to 10% off four `jwst` models at once, 0 to
5% **slower** for the gradient, and nothing on `euclid` or where most pixels have no sub-pixels.

**Experiment.** The whole likelihood, old and new on every draw, the order swapped every draw. Draws are from the
central 20% of each prior. Both are compiled first. One core, 64-bit, the XLA flags of the RAL CPU rows.

- **Deciding:** `jwst`, 40 draws, seed 8000, called as a search calls it (`vector`).
- **Checks,** 20 draws each, seed 8100: `jwst` four models at once (`batch`), `gradient`, as the breakdown calls it
  (`instance`), and with over-sampling 4, 2, 1 in place of 4, 2, 2; `hst`; `euclid`.

**Decision rule,** on the median over draws of the whole-call saving:

- **Yes:** the deciding row at least 10% faster, the 95% interval of its median above 3%, `batch` not slower, and
  every log likelihood in every row within 1 part in 10^9. (The committed tolerance is 1 part in 10^4.)
- **No:** under 3% faster, slower, or a log likelihood outside that.
- **Unclear:** anything else.

**The change is proposed for the library only if** the outcome is yes and no check row is more than 3% slower. A
check row over that limit is repeated once with 40 new draws (seed 8200), and the repeat decides.

**Noise.** Five other workers use the other cores, so the limit of earlier notes on a reference factorisation
cannot be met. It is recorded, and the interval above takes its place.

**Stop** when the rows are done or after 30 minutes of running. The times are not reference speeds.
