# Why the CPU positive-only solver stops early, and a start that needs no memory

Follows [adaptation_nnls_block_start_wider.md](adaptation_nnls_block_start_wider.md), part C, which found
that `fnnls_cholesky` can return a fit thousands of log likelihood units short of the best one. The human
asked on 2026-12-25 for the cause, and whether the better start works for every fit on its own, without
using anything from an earlier fit in a sampler run.

## Cause, found on saved systems from that work

**A fixed threshold, not a singular matrix.** The solver treats a value at or below `2.2e-16 x n` (about
3e-13) as zero. Strong adaptive regularization gives some pixels a diagonal of 1e16 to 1e22, and their
correct values are as small as 1e-20. Such a value is added, found "zero", and removed at once. After three
steps like that the solver stops. Once each value is put in its own units the matrices are ordinary
(condition number 5e6 for imaging, 1e10 for many galaxies). The earlier page and the PyAutoMind bug prompt
called them nearly singular; that was wrong.

On the 22 failing systems tried, making the threshold follow each value's scale, `2.2e-16 x n / sqrt(diagonal)`,
reached SciPy's answer every time. So did rescaling the matrix, which the JAX solver already does by default. The
threshold is the smaller change: it leaves the matrix and the stored factorisation alone.

## Plan, written before the deciding runs

**Test 1, the answer.** 240 new models from the central 90% of the priors (8 cells, 30 each, seed 6000),
for `main`, the threshold fix alone, and the fix with the block start (version 3).
Pass: with the fix, no solve is more than 0.01 log likelihood units short of SciPy's.

**Test 2, ordinary models.** 16 cells, two streams of 16 new models each: independent draws from the
central 20% (seed 6100) and a walk of 1% steps (seed 6200). Solver memory on, the library default.
Pass for the fix alone: every log likelihood agrees with `main` to 1 part in 10^9, and no cell is more
than 3% slower at the median.

**Test 3, no memory.** On the same calls: the fix and block start with the memory emptied before every
model, against `main` with its memory. **Yes**, the memory can go, if no cell in either stream is more than
3% slower. Otherwise the table says where it still pays.

A cell over a limit, or with a noisy reference (90th over 10th percentile above 1.3), is repeated once on
24 new models, alone on the machine, and the repeat decides (seeds 6300 and 6400).

Scripts: `nnls_gives_up.py`, `nnls_memory_free.py`. Patches and results:
`results/misc/likelihood_breakdown/nnls_tolerance/`.
