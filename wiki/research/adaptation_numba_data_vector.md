# Can the group Delaunay "Curvature matrix F" and "Data vector D" rows be made faster on CPU?

Two suggestions from `pyauto-brain adaptation suggest`, both for the group likelihood with a Delaunay
source on `euclid`: `speed-group-delaunay-cpu-curvature-matrix-f-numba` (29% of the call in a breakdown 58
days old) and `speed-group-delaunay-cpu-data-vector-d-numba` (24%).

## The curvature matrix: already answered, yes

[The tiles experiment](adaptation_curvature_tiles.md) timed this likelihood on 2026-12-26, with old and new
code on the same draws. The whole call became 12.4% faster, the slowest draw 7.5% faster, and every log
likelihood agreed to 1 part in 10^15. That change is merged (PyAutoLabs/PyAutoArray#793). It passes the 10%
that the suggestion asks for, so nothing was run again.

One difference from the suggestion: that row had 12 pairs of calls, not 20, because it was a check that the
change did no harm and not a deciding run.

## The data vector: plan, written before the deciding runs

**The breakdown, measured again.** With this week's merged library (PyAutoArray d446a84b), on one core of
this container, median call 480 ms. Milliseconds per call:

| Part | Time |
|---|---:|
| Curvature matrix `F` | 125 |
| Data vector `D`, as the breakdown times it | 141 |
| - images of the 40 lens-light Gaussians | 36 |
| - their PSF blur | 36 |
| - Delaunay triangles, their corners and the mapping tables | 23 |
| - Delaunay interpolation weights | 18 |
| - fingerprint of the lens light, to see if it can be reused | 14 |
| - the data weighted by the PSF | 8 |
| - the rest, including the sum that is `D` | 6 |

So the row is mostly not the data vector. The likelihood computes things when they are first needed, and
`D` is the first to need the blurred lens light and the source mapping.

**Change,** three parts, all in PyAutoArray and NumPy only:

1. The PSF blur of many images uses the kernel transform and the frame that `ConvolverState` already holds.
   SciPy transformed the kernel on every call, on a larger frame.
2. The interpolation weights are worked out one coordinate at a time. They are bit-identical.
3. The data weighted by the PSF uses the same FFT, in place of a direct sum.

`old` and `new` both include the smaller FFT frame of
[the other experiment of this shift](adaptation_psf_image_fft.md), so its gain is not counted here.

**Pilot,** eight draws, seed 1, not reused: 3.4% off the whole call. The plan therefore expects "unclear"
or "no". It is run because the change is small and helps every likelihood with a pixelized source.

**Experiment.** The whole likelihood, old and new on every draw, the order swapped every draw, value-keyed
memos emptied before every call, one thread, solver memo off, the other agents' jobs held back.

- **Deciding:** group Delaunay `euclid`, 20 draws, seed 7000.
- **Must not be more than 3% slower,** 12 draws each, seed 7100: group rectangular, group with a
  Gaussian-light source, several-galaxy Delaunay, imaging rectangular `hst`, imaging Delaunay `euclid`.

**Decision rule,** on the median over draws of the whole-call saving:

- **Yes:** at least 10% faster, no other cell more than 3% slower, and every log likelihood in every cell
  agrees to 1 part in 10^9. The likelihood's committed tolerance is 1 part in 10^4.
- **No:** under 3% faster, slower, or a log likelihood outside that.
- **Unclear:** anything else.

**Noise and stop.** As in [the other experiment](adaptation_psf_image_fft.md): a run counts only if the
fixed factorisation's 90th percentile is within 1.3 times its 10th, and is repeated on new draws (seed +
10) at most twice. A cell more than 3% slower is repeated once with 24 draws, and the repeat decides. Stop
when the runs are done or after 30 minutes of running. These are not reference speeds.

## Result: unclear

Run on 2026-12-27 in one quiet window of two minutes. An earlier window was withdrawn before anything ran,
because another job held the machine. Every row counted at the first attempt: the noise ratio was between
1.05 and 1.12, against a limit of 1.3.

| Cell | Draws | Old | New | Median saving | Slowest draw | `D` row |
|---|---:|---:|---:|---:|---:|---:|
| Group Delaunay `euclid` (deciding) | 20 | 456 ms | 437 ms | **5.3%** | 1.0% faster | 132 -> 106 ms |
| Group, Gaussian-light source | 12 | 156 ms | 139 ms | 11.3% | 8.3% faster | not timed |
| Imaging rectangular `hst` | 12 | 510 ms | 471 ms | 5.2% | 1.9% faster | 143 -> 115 ms |
| Imaging Delaunay `euclid` | 12 | 284 ms | 274 ms | 4.5% | 1.3% slower | 37 -> 29 ms |
| Several-galaxy Delaunay | 12 | 431 ms | 411 ms | 4.0% | 2.5% slower | 90 -> 70 ms |
| Group rectangular | 12 | 461 ms | 439 ms | 3.8% | 0.5% faster | 128 -> 112 ms |

The `D` row is 20% shorter, but the whole call gains 5.3%, short of the 10% needed. By the rule the outcome
is **unclear**. No cell is slower on the median, and every log likelihood agrees to 4 parts in 10^15.

**What is left in the row.** About 106 ms, most of it real work: the 40 Gaussian images, their blur and
finding the Delaunay triangles. To reach 10% on this call, another 20 ms or so must go. The fingerprint of
the lens light (14 ms) is the only part that a search with free lens light gets nothing from. It was left
alone because a wrong fingerprint would return a wrong answer.

**Library change.** Branch `adaptation/numba-data-vector` of PyAutoArray, on top of
`adaptation/psf-image-fft`, with unit tests. It is saved here as
`results/misc/likelihood_breakdown/numba_data_vector/numba_data_vector.patch`, which needs the other patch
first. It changes NumPy paths only, so no JAX path and no gradient. The blur is used by every NumPy fit with
linear light profiles, not only by the numba likelihoods.

**What this does not cover.** One AVX-512 cloud machine, one thread, and 21 x 21 kernels. Small kernels
still use SciPy's direct sum. Models whose lens light is fixed gain less, because the blurred images are
then remembered. Over-sampled PSFs keep the old code.

Script: `scripts/misc/likelihood_breakdown/numba_data_vector.py`. Results:
`results/misc/likelihood_breakdown/numba_data_vector/`.
