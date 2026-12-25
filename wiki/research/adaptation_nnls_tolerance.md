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

# Results, 2026-12-25

All on one 4-core cloud container, one thread, not a reference machine.

## Test 1, the answer: pass

240 new models. One interferometer model could not be checked: its matrix could not be factorised, and
the likelihood raises `FitException` with every version.

| Version | Solves checked | Over 1 log likelihood unit short | Worst |
|---|---:|---:|---:|
| `main` | 239 | 57 | 14,963 |
| Threshold fix | 239 | **0** | 5e-11 |
| Threshold fix and block start | 239 | **0** | 7e-11 |

`main` falls short in all six imaging, group and many-galaxy cells with a pixelized source, for 7 to 12
of 30 models each. It never does in the interferometer or MGE cells.

## Test 2, ordinary models: the threshold fix passes

23 of the 32 runs were noisy or over a limit and were repeated, as planned. Deciding runs:

- **Speed:** the largest median slowdown is 1.0%.
- **Values:** every log likelihood agrees with `main` to 6e-14 or better.

The threshold fix with the block start, memory on, is not slower than 1.7% in any cell. In the earlier work
version 3 was 3.9% slower on the datacube walk; here it is 1.7%, on other models. That limit was set for the
earlier runs, so this does not turn that failure into a pass.

## Test 3, no memory: it works on every fit, but the memory still pays between close models

Median saving against `main` with its memory. Negative is slower.

| Likelihood | Independent, no memory | Independent, with memory | Close, no memory | Close, with memory |
|---|---:|---:|---:|---:|
| Datacube Delaunay | 45% | 29% | -10% | -2% |
| Interferometer Delaunay | 29% | 29% | -24% | -1% |
| Several-galaxy Delaunay | 23% | 32% | 14% | 23% |
| Two-dataset Delaunay | 23% | 27% | 0% | 14% |
| Imaging Delaunay | 22% | 26% | -25% | 5% |
| Imaging DelaunayNN | 21% | 24% | -27% | 3% |
| Many-galaxy Delaunay | 15% | 20% | 27% | 25% |
| Many-galaxy rectangular | 8% | 12% | -7% | 4% |
| Imaging rectangular | 8% | 7% | -34% | -1% |
| Interferometer rectangular | 5% | 3% | -10% | 4% |
| Several-galaxy rectangular | 4% | 11% | -23% | 3% |
| Group rectangular | 4% | 4% | -9% | 0% |
| Group Delaunay | -1% | 3% | 4% | 9% |
| MGE (three cells) | -1% to 0% | -1% to 0% | -1% to 0% | 0% |

"Independent" is unrelated models from the central 20% of the priors. "Close" is a walk of 1% steps.

- **The start is generic.** It is computed from the one model's own matrix and vector. It needs no earlier
  fit, and with the threshold fix it reached the best solution on every solve checked.
- **Without memory it is never more than 1.1% slower on independent models,** and up to 45% faster.
- **By the rule the memory cannot simply go.** On close models, 9 of 16 cells are 7 to 34% slower without it.
- **With the threshold fix the memory changes only the time.** It was the early stop that let the answer
  depend on the start.

A real search sends something between the two streams, and moves towards close models as it converges. Which
one it resembles was not measured.

## Options

1. **The threshold fix alone** (`tolerance_fix.patch`). It changes only models where `main`
   stops early, and costs no measurable time. Recommended first.
2. **The fix, the block start and the memory** (`block_start_and_tolerance_fix.patch`). Fastest here, and
   correct. It still needs the laptop or RAL tests: threads, a replayed Nautilus run, one whole fit.
3. **The fix and the block start, no memory.** Simplest: every fit stands alone. It gives up 7 to 34% on
   close models in 9 cells.

Rescaling the matrix also cures the fault, but it means scaling and unscaling the stored factorisation too.
Raising an exception instead would throw away models that can be solved.

Both patches pass the whole PyAutoArray test suite (3,396 and 3,422 tests). Their new tests fail on `main`.

## Not tested

- JAX. It uses a different solver, and this fix does not touch it.
- Whether any past fit was affected. The affected models checked earlier were all very poor fits.
- More threads, other machines, and a real search.
