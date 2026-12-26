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
