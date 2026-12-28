# Three slow steps of the numba likelihoods, measured again

From `pyauto-brain adaptation suggest`:

- `speed-imaging-rectangular-cpu-reconstruction-solve-blas`
- `speed-multi-galaxy-rectangular-cpu-curvature-matrix-f-numba`
- `speed-multi-galaxy-delaunay-cpu-data-vector-d-numba`

**Answer: none of the three steps can take 10% off its call with anything tried here.** All three are recorded as
"unclear": the ideas tried fall short, which does not prove that no idea would work. The best result is a side one.
The unmerged data-vector patch takes 8.4% off imaging rectangular `jwst`, also short of 10%.

The timings behind them are about 59 days old. PyAutoArray #788, #793 and #796 have merged since, so each step was
profiled again on today's `main`.

## The steps today

Eight draws per cell under `cProfile`, one core of a shared container, solver memo off. The whole call is timed
without the profiler. The solver's memory of earlier models would make the solve cheaper in a search.

| Cell | Whole call | Step | Time | Share |
|---|---:|---|---:|---:|
| Imaging rectangular, `jwst` | 1,062 ms | solve | 170 ms | 16% |
| Several-galaxy rectangular, `hst` | 557 ms | curvature matrix `F` | 127 ms | 23% |
| Several-galaxy Delaunay, `hst` | 526 ms | data vector `D` | 106 ms | 20% |

To take 10% off the call, the solve must lose 62% of its time, `F` 44% and `D` 50%.

## The solve and the curvature matrix: nothing run on the whole likelihood

**Solve, imaging rectangular.** It took 306 ms in the old breakdown and has had [a block start](adaptation_nnls_block_start.md) and
[block moves](adaptation_nnls_block_moves.md) since. Of today's 170 ms, 118 ms is seven factorisations of a matrix
of about 1,000 values, to find which source pixels are positive. Tried on the real matrices of six models:

- **Single precision for the search:** the factorisation failed for five of the six. The matrices are too
  ill-conditioned.
- **Starting from the sign of the data vector** instead of all pixels: the same number of factorisations.
- **Handing over to block moves sooner** was tried before, and saved 3 ms at most.

**Curvature matrix, several-galaxy rectangular.** This is already [the tiles](adaptation_curvature_tiles.md) of #793, which took 9.4%
off this call. Of the 122 ms in the tiles code, the matrix products take 49 ms, blurring 19 ms and adding the tiles
up 15 ms, on three models. Nine tile shapes were timed on the same models. The best, 8 x 12, takes 113 ms against
122 ms for the 8 x 16 in use: 2% of the call.

## The data vector: plan, written before the deciding runs

[An earlier experiment](adaptation_numba_data_vector.md) made `D` 20% shorter with a patch that is not merged. It took 4.0% off this call in
12 draws, which was "unclear". A pilot today tried one more idea, averaging the sub-pixels of the Gaussian images
in layers, as [the JAX change](adaptation_mge_mapping_matrix.md) does. On NumPy it saves 1.5 ms per 20 images, 0.3% of the call. It is dropped.

`D` is a much larger share on `jwst` imaging: 481 of 1,062 ms, of which 165 ms is the blur that the patch makes
faster. The earlier experiment did not time that cell. Both are run here.

**Change.** The same patch, applied to today's PyAutoArray `main`, unchanged.

**Experiment.** `numba_data_vector.py`, unchanged: the whole likelihood, old and new on every draw, the order
swapped every draw, memos emptied before every call, one thread.

- **Question 1, several-galaxy Delaunay `hst`:** 40 draws, seed 8700. Expected: about 4%, so "unclear".
- **Question 2, imaging rectangular `jwst`:** 30 draws, seed 8700. No pilot was run.
- **Checks:** several-galaxy rectangular and imaging Delaunay `euclid`, 12 draws each, seed 8710.

**Decision rule,** for each question alone, on the median over draws of the whole-call saving:

- **Yes:** at least 10% faster, the 95% interval of the median above 3%, no check more than 3% slower, and every
  log likelihood within 1 part in 10^9. (The committed tolerance is 1 part in 10^4.)
- **No:** under 3% faster, slower, or a log likelihood outside that.
- **Unclear:** anything else.

A check over the 3% limit is repeated once with 24 new draws (seed 8720), and the repeat decides.

**Noise and stop.** Other work runs on the other cores, so the earlier noise limit would reject every run. The 95%
bootstrap interval replaces it, as in [the Gaussian-light experiment](adaptation_mge_mapping_matrix.md). Stop when the rows are done.

## Result: unclear for both questions

Run on 2026-12-28 between 12:00 and 12:04 UTC, once each, with other work on the other cores.

| Cell | Draws | Old | New | Median saving | 95% interval | `D` step |
|---|---:|---:|---:|---:|---:|---:|
| Several-galaxy Delaunay `hst` (question 1) | 40 | 538 ms | 497 ms | **4.1%** | 2.0 to 5.8% | 108 -> 86 ms |
| Imaging rectangular `jwst` (question 2) | 30 | 1,052 ms | 965 ms | **8.4%** | 6.6 to 11.4% | 471 -> 398 ms |
| Several-galaxy rectangular `hst` | 12 | 511 ms | 495 ms | 3.9% | -1.1 to 6.7% | 110 -> 89 ms |
| Imaging Delaunay `euclid` | 12 | 327 ms | 313 ms | 2.0% | 0.3 to 5.2% | 39 -> 33 ms |

Both questions are between 3% and 10%, so by the rule both are **unclear**. No cell is slower on the median, and every
log likelihood agrees to 4 parts in 10^15. The several-galaxy number repeats the 4.0% of the earlier experiment.
Single draws scatter from 16% slower to well over 10% faster, which is the shared machine.

**Is the patch worth merging?** It is faster on the median in every cell timed, here and before, and gives the same
answer, but it does not pass the 10% rule in either deciding row. That is a decision for a person.

**What is left.** On `jwst` the `D` step still takes about 400 ms, 40% of the call, and it is the place to look
next. Most of it is evaluating the Gaussian images of the lens light, blurring them, and building the source mapping.

**What this does not cover.** Other cores and machines, more than one thread, and searches, where the solver
remembers earlier models. The solve and `F` ideas were timed alone, on three to six models, and not on the whole call.
The solve was measured only on `jwst`, and the several-galaxy cells only at their `hst` pixel scale.

Script: `scripts/misc/likelihood_breakdown/numba_data_vector.py`, run with the patch in
`results/misc/likelihood_breakdown/numba_data_vector/` on PyAutoArray `1c08d3b5`. Results:
`results/misc/likelihood_breakdown/numba_steps_rechecked/`.
