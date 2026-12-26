# Can the numba curvature matrix be made faster by squaring the blurred mapping matrix in tiles?

Adaptation (experiment orchestrator) chose this itself on 2026-12-26, from
`pyauto-brain adaptation suggest`: `speed-imaging-rectangular-cpu-f-mapper-mapper-block-sparse-op`, and
the same step in the Delaunay likelihood, `speed-imaging-delaunay-cpu-f-mapper-mapper-block-sparse-op`.
The plan below was committed after a kernel-only pilot and before any whole likelihood was timed.

## Plan, written before the deciding runs

**Question.** Can the source x source block of the curvature matrix `F` be made faster in the imaging
rectangular and Delaunay likelihoods on CPU, without changing the answer?

**What is known.** The library adds up stored pairs of image pixels, one at a time (PyAutoArray#508).
Every earlier attempt kept those pairs: the direct loop, a touched-index version (#275),
[an image-plane sum](adaptation_curvature_image_accumulator.md) (6% on the whole call) and
[dropping tiny pairs](adaptation_psf_precision_trim.md) (helps only a Gaussian PSF).

**Change.** Do not use the pairs. `F = B^T B`, where `B` is the PSF-blurred mapping matrix divided by the
noise. `B` is too large to form whole, but an 8 x 16 pixel tile of the image sees only a few hundred
source pixels. So form `B` for one tile at a time as a small dense matrix, square it with one BLAS call
(`dsyrk`) and add it to `F`. This holds for any PSF.

**When it should not be used.** With coarse pixels a tile sees most of the source, and the pilot was 1.7
times slower on Euclid. The library therefore counts both costs for each model and picks the cheaper:
tiles if their squared source pixels come to at most 0.2 of the pairwise operations.

**Pilot, kernel only, two draws per cell (seed 1, not reused).** Milliseconds, one thread:

| Cell | Pairs | Tiles | Share |
|---|---:|---:|---:|
| Rectangular `hst` | 147 | 86 | 0.09 |
| Rectangular `jwst` | 369 | 129 | 0.03 |
| Delaunay `hst` | 143 | 96 | 0.13 |
| Group rectangular `euclid` | 183 | 110 | 0.09 |
| Rectangular `euclid` | 44 | 74 | 0.34 |

The limit of 0.2 was picked on these and on smaller masks cut from them.

**Experiment.** The whole likelihood, old and new on every draw, order swapped every draw, value-keyed
memos emptied before every call, one thread, solver memo off, nothing else running.

- **Deciding:** rectangular `hst` and Delaunay `hst`, 20 draws each, seed 5000. Each answers its own
  question.
- **Must not be more than 3% slower,** 12 draws each, seed 5100: rectangular `euclid` and `jwst`,
  Delaunay `euclid`, group and several-galaxy with Delaunay and rectangular sources, two-dataset Delaunay,
  and rectangular `hst` with four BLAS threads instead of one.

**Decision rule,** on the median over draws of the whole-call saving, for each deciding cell:

- **Yes:** at least 10% faster, no other cell more than 3% slower, and every log likelihood in every cell
  agrees to 1 part in 10^9.
- **No:** under 3% faster, slower, or a log likelihood outside that.
- **Unclear:** anything else.

**Noise.** A fixed factorisation is timed before every call. A run where its 90th percentile is more than
1.3 times its 10th does not count and is repeated on new draws (seed + 10), at most twice. A cell that is
more than 3% slower is repeated once in the same way with 24 draws, and the repeat decides.

**Stop** when the runs above are done, or after 30 minutes of running. The machine is a 4-core cloud
container, so the times only compare the two kernels and are not reference speeds.

**If yes:** a draft PR on PyAutoArray, after its tests pass.

## Version 1: unclear on both cells

| Cell | Draws | Pairs | New | Median saving | Slowest draw | `F` step |
|---|---:|---:|---:|---:|---:|---:|
| Rectangular `hst` (deciding) | 20 | 857 ms | 787 ms | **9.97%** | 5.8% slower | 171 -> 102 ms |
| Delaunay `hst` (deciding) | 20 | 837 ms | 772 ms | **6.5%** | 3.1% faster | 148 -> 98 ms |
| Rectangular `jwst` | 12 | 1,596 ms | 1,301 ms | 17.3% | 14.5% faster | 389 -> 130 ms |
| Rectangular `euclid` (pairs chosen) | 12 | 337 ms | 349 ms | -1.2% | 7.9% slower | 42 -> 45 ms |
| Delaunay `euclid` (pairs chosen) | 12 | 426 ms | 419 ms | 0.6% | 2.5% slower | 41 -> 42 ms |
| Group rectangular | 12 | 736 ms | 670 ms | 9.1% | 7.9% faster | 185 -> 118 ms |
| Group Delaunay | 12 | 703 ms | 661 ms | 5.8% | 1.6% faster | 170 -> 134 ms |
| Several-galaxy rectangular | 12 | 533 ms | 516 ms | 2.5% | 1.7% slower | 129 -> 109 ms |
| Several-galaxy Delaunay | 12 | 628 ms | 613 ms | 1.3% | 2.6% slower | 123 -> 115 ms |
| Two-dataset Delaunay | 12 | 1,658 ms | 1,569 ms | 5.5% | 4.2% faster | 287 -> 197 ms |
| Rectangular `hst`, 4 threads (repeat) | 12 | 1,036 ms | 872 ms | 13.4% | 57% slower | 156 -> 102 ms |

No cell got more than 3% slower and every log likelihood agrees to 5 parts in 10^14. But neither deciding
cell reaches 10%, so by the rule both are **unclear**. The first four-thread run was too noisy to count
(1.37 against a limit of 1.3), so the table shows its repeat. Even that one varies a lot between draws.
Patch: `results/misc/likelihood_breakdown/curvature_tiles/version_1/version_1.patch`.

## Version 2, planned before its deciding runs

**Change.** The tiles also give the block of `F` between the source and the lens-light Gaussians, which the
library gets by convolving every Gaussian again with an FFT. The Gaussians' images, divided by the noise,
become more rows of each tile's matrix, so the one BLAS call gives both blocks. And BLAS now writes into
one buffer, instead of about 1 MB of new memory per tile. The limit of 0.2 is unchanged.

This goes beyond the step the suggestion named, because the tiles are what make the second block cheap.
The timed step is now the whole of `F`.

**Pilot,** four draws, seed 1: a first form of this saved 20% on rectangular `hst` and 9% on Delaunay
`hst`. Moving the Gaussians into the one BLAS call then took another 7 to 13 ms off the step, timed on its
own. These draws are not reused.

**Runs and rule.** The same cells, numbers of draws, rule and noise limits as version 1, on new draws: seed
5200 for the two deciding cells and 5300 for the others.

## Version 2: yes on both cells

| Cell | Draws | Pairs | New | Median saving | Slowest draw | `F` step |
|---|---:|---:|---:|---:|---:|---:|
| Rectangular `hst` (deciding) | 20 | 728 ms | 623 ms | **16.1%** | 11.5% faster | 238 -> 112 ms |
| Delaunay `hst` (deciding) | 20 | 787 ms | 676 ms | **14.6%** | 4.9% faster | 232 -> 118 ms |
| Rectangular `jwst` | 12 | 1,503 ms | 1,073 ms | 29.2% | 25.8% faster | 607 -> 168 ms |
| Group rectangular | 12 | 711 ms | 595 ms | 16.9% | 12.8% faster | 244 -> 123 ms |
| Two-dataset Delaunay | 12 | 1,483 ms | 1,286 ms | 12.8% | 7.5% faster | 445 -> 229 ms |
| Group Delaunay | 12 | 692 ms | 602 ms | 12.4% | 7.5% faster | 218 -> 136 ms |
| Several-galaxy rectangular | 12 | 555 ms | 503 ms | 9.4% | 8.2% faster | 162 -> 106 ms |
| Several-galaxy Delaunay | 12 | 584 ms | 544 ms | 6.1% | 2.6% faster | 147 -> 115 ms |
| Rectangular `euclid` (pairs chosen) | 12 | 321 ms | 322 ms | -0.3% | 5.3% slower | 61 -> 62 ms |
| Delaunay `euclid` (pairs chosen) | 12 | 421 ms | 421 ms | -0.5% | 2.9% slower | 60 -> 59 ms |
| Rectangular `hst`, 4 threads (repeat) | 12 | 862 ms | 755 ms | 12.8% | 27% slower | 247 -> 128 ms |

Both deciding cells pass 10%, no cell is more than 3% slower, and every log likelihood agrees to 2 parts in
10^14. By the rule the outcome is **yes** for both. The `F` step here is all of `F`, so it is not the same
quantity as in version 1's table.

The first four-thread run was too noisy to count (1.34 against a limit of 1.3), so the table shows its
repeat, which only just counts (1.297). Single draws with four threads vary by tens of percent either way.

Library change: PyAutoLabs/PyAutoArray#793, a draft PR.

**What this answers beyond the two questions.** The group rectangular curvature matrix, which
[the image-plane sum](adaptation_curvature_image_accumulator.md) left as unclear at 6%, is now 16.9% faster
on the whole call.

**What this does not cover.**

- One AVX-512 cloud machine. The gain rests on BLAS speed, so the limit of 0.2 should be checked on RAL's
  CPUs, and with many processes sharing memory, before anyone quotes a speed-up.
- Two sources at once. Each source's own block uses the tiles; the block between two sources still uses pairs.
- `ao`, the largest dataset, was not run. Its many pixels per source pixel should suit the tiles best.
- Memory. The stored pairs are still built, because other code reads them. A single-source likelihood that
  always uses tiles would not need them, and they are the largest array in each process.
- JAX, which has its own route and is unchanged.

**The breakdown scripts now need care.** They time the source x source block and the source x lens-light
block separately. The likelihood computes both at once when it uses tiles, so those two rows add up to more
than it spends.

Script: `scripts/misc/likelihood_breakdown/curvature_tiles.py`. Results and patches:
`results/misc/likelihood_breakdown/curvature_tiles/`.

## Found on the way: a PSF with negative values gives a wrong answer today

`psf_precision_operator_sparse_from` stores a pair of image pixels only if its value is above zero. A PSF
with negative values has negative pairs, and they are dropped without a warning. The library builds this
operator by default for CPU fits. On the simulated `euclid` lens with a 20 x 20 rectangular source, adding
oscillating wings to the PSF changes the log evidence, against the dense route, by:

| Wings, as a share of the peak | Error in log evidence |
|---:|---:|
| none | 0 |
| 1e-5 | -0.002 |
| 1e-4 | -0.31 |
| 1e-3 | -33 |
| 3e-3 | -289 |

The tiles do not have this fault, but they are switched off for such a PSF so that this change alters no
answer. The bug is filed in PyAutoMind. Script:
`scripts/misc/likelihood_breakdown/negative_psf_pairs.py`.

## Five other suggestions that already had an answer

The planner still suggested speeding up the positive-only solve in five likelihoods. The block start
(PyAutoLabs/PyAutoArray#788, merged 2026-12-26) had already been measured in all five, so nothing was run
again. The savings are those of the merged version, from
[the solver tests](adaptation_nnls_tolerance.md), judged by the usual 10%:

| Likelihood | Unrelated models | Similar models | Outcome |
|---|---:|---:|---|
| Several-galaxy Delaunay | 32% | 23% | yes |
| Two-dataset Delaunay | 27% | 14% | yes |
| Several-galaxy rectangular | 11% | 3% | yes, for unrelated models only |
| Group Delaunay | 3% | 9% | unclear |
| Imaging rectangular | 7% | -1% | unclear |
