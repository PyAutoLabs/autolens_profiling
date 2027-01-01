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

## Result: yes, where most pixels have sub-pixels

Run on 2026-12-28 between 11:25 and 11:30 UTC, once each, with other work on the other cores.

| Call | Draws | Old | New | Median saving | 95% interval |
|---|---:|---:|---:|---:|---:|
| `jwst`, one model as a search calls it (deciding) | 40 | 105 ms | 87 ms | **16.1%** | 13.1 to 18.4% |
| `jwst`, four models at once | 20 | 430 ms | 379 ms | 12.1% | 10.5 to 14.8% |
| `hst` | 20 | 43 ms | 40 ms | 10.8% | 6.5 to 15.6% |
| `jwst`, value and gradient | 20 | 386 ms | 376 ms | 3.3% | -6.8 to 8.0% |
| `jwst`, over-sampling 4, 2, 1 | 20 | 113 ms | 109 ms | 2.2% | -5.4 to 5.7% |
| `jwst`, as the breakdown calls it | 20 | 194 ms | 190 ms | 1.0% | -1.2 to 4.7% |
| `euclid` | 20 | 9.2 ms | 9.1 ms | 1.0% | -0.1 to 2.5% |

The deciding row passes 10%, its interval is above 3%, four models at once are faster, and no check row is slower
on the median. Every log likelihood agrees to 3 parts in 10^16 and every gradient to 2 parts in 10^15 of its
largest component. By the rule the outcome is **yes**, and the change is proposed for the library.

**Where it does not help.**

- **Over-sampling 4, 2, 1.** Only the central 317 of 42,737 pixels then have sub-pixels, so little was stored.
  The cells here use 4, 2, 2, where every pixel has at least four.
- **The breakdown and runtime scripts.** They give every Gaussian its own centre and shape, so the library cannot
  see that they share a geometry, and it takes the old route. Their rows will not move.
- **Small images** such as `euclid`, whose over-sampled images fit in the processor's cache.

**The gradient is not settled.** The pilots had it up to 5% slower and this run has it 3% faster. The interval
covers both. Compiling the gradient took longer, 12 s against 7 s, once.

**Library change.** Branch `adaptation/shared-radii-sub-pixels` of PyAutoGalaxy, with a test, saved here as
`results/misc/likelihood_breakdown/mge_sub_pixel_layers/mge_sub_pixel_layers.patch`. It touches JAX only, and only
light profiles that share a centre and shape. NumPy is unchanged.

**What this does not cover.** GPUs, where memory traffic is a different cost: time it there before quoting a
gain. RAL's CPUs, 32-bit runs, and the batches of 100 models that Nautilus sends. Single draws vary by tens of
percent on this shared machine; one was 48% slower.

Script: `scripts/misc/likelihood_breakdown/mge_sub_pixel_layers.py`. Results:
`results/misc/likelihood_breakdown/mge_sub_pixel_layers/`.
