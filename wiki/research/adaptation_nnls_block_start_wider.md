# Does the CPU block start help on every likelihood, or only where it was first tested?

> **Corrected 2026-12-25:** part C blames nearly singular matrices for the early stop. The cause is a fixed
> threshold for calling a value zero, and there is a fix: [adaptation_nnls_tolerance.md](adaptation_nnls_tolerance.md).

The follow-up the human asked for on 2026-12-25 ("its good research but not ready for merge it needs more
expansive research"). The first tests are in [adaptation_nnls_block_start.md](adaptation_nnls_block_start.md);
the change is PyAutoLabs/PyAutoArray#788, a draft, tested here at `cbb784d42`. This is the part of the
PyAutoMind plan `draft/research/autoarray/nnls_block_start_wider_tests.md` that a cloud session can run.

## Plan, written before the deciding runs

A pilot of two draws per cell (seed 1) checked that every cell runs. It was too small and too noisy to
decide anything, but it was seen before this rule was written: most Delaunay cells got faster, and some
rectangular and several-galaxy cells looked slower. Its draws are not reused.

**Experiment A, likelihoods.** Sixteen CPU cells: imaging Delaunay, DelaunayNN and rectangular (`euclid`);
interferometer Delaunay and rectangular (`sma`); datacube Delaunay (4 channels); two-dataset Delaunay; and
group, several-galaxy and many-galaxy with Delaunay, rectangular and MGE sources. Each in two streams:

- `iid`, solver memo off: 12 draws from the central 20% of every prior, seed 1000;
- `walk`, memo on (the library default): 12 neighbouring models, 1% of each prior apart, seed 2000.

Old and new start on every draw, order swapped, value-keyed memos emptied before every call, one thread,
two cells at a time on four cores.

**Rule for A**, on the median over draws of the whole-call saving:

- **Pass:** no cell in either stream more than 3% slower, and every log likelihood agrees to 1 part in 10^9.
- **Fail:** any cell more than 3% slower, or a log likelihood outside that.
- A cell that is more than 3% slower, or whose reference factorisation is noisy (90th percentile over 1.3
  times the 10th), is repeated once with 24 new draws, alone on the machine. The repeat decides.
  If the repeat is noisy too, that cell is unclear.

**Experiment B, size.** Solver only, imaging Delaunay and rectangular at about 500, 1,250, 2,500 and 4,000
source pixels: the old start against stopping limits of 5, 10, 20, 40, 80 and 160, on 6 draws, seed 3000.
It says whether 20 is still a good limit at other sizes. Descriptive: no pass or fail.

**Experiment C, poor fits.** `wide` draws from the central 90% of every prior, 30 each on six cells, seed
4000. Pass: every log likelihood agrees to 1 part in 10^9, and a model one start rejects the other
rejects in the same way. Failed factorisations are counted.

**Experiment D, slow draws.** From the records of A: what the draws that got slower have in common.

**What a pass would mean.** Only that the cloud half found no reason against merging. Threads on real
hardware, a replayed Nautilus run and a whole fit still need the laptop or RAL. A fail means #788 should
not be merged as it is.

**Limits.** 90 minutes in all. No library change is made to rescue a result: an idea that comes out of
this is tested on new draws, under a rule written first, and labelled as such.

Scripts: `nnls_block_start_wider.py` and, for the count in C, `nnls_gives_up.py`, both in
`scripts/misc/likelihood_breakdown/`. Results: `results/misc/likelihood_breakdown/nnls_block_start_wider/`.

## A, for #788 as it stands (version 2): fail

Every quiet `iid` cell was level or faster. But on the walk with the memo on, five cells stayed more than
3% slower in quiet repeats of 24 draws: imaging Delaunay 6.7%, imaging rectangular 6.1%, datacube Delaunay
5.3%, DelaunayNN 4.9%, interferometer Delaunay 3.4%. By the rule, #788 should not be merged as it is.

**Why the first tests missed it.** Their walk drifted until the memo's seed was often poor, where the block
start helps. With a good seed (about 20 values wrong) there is nothing to save, only overhead.

**Cause,** found on pilot draws (walk, seed 3):

1. `fnnls` lists its set in the order values were added, because the last ones are cheap to remove. The
   block start sorted the memo's set even when it changed nothing. Cost: about 9 ms on Delaunay.
2. The block step copied the matrix once more than it needed to. Cost: about 5 to 8 ms.

**A fault in this script,** found at the same time: it kept the new start's factorisation in memory after
the solve, which the library does not, and that slowed the rest of the call by a few ms. The runs above
have that bias against the new start. On pilot draws without it, version 2 was still 4.7% slower on imaging
Delaunay, and 2.7% on rectangular. The five cells are run again below without it.

## Version 3, planned before its deciding runs

**Change.** A seed that is good enough goes back in its own order, with a factorisation in that order, and
the restricted matrix is factorised in place. The limits (20 and 40) are unchanged. Patch:
`results/misc/likelihood_breakdown/nnls_block_start_wider/version_3/version_3.patch`.

**Runs.** All 16 cells in both streams with version 3, 24 new draws each (seeds 1200 and 2200), two at a
time. The five failing cells also with version 2, same draws, to separate the change from the script's fix.

**Rule.** The rule for A, unchanged, including one repeat (24 new draws, seeds 1300 and 2300, alone) for a
cell that is noisy or more than 3% slower. B and C are run with version 3.

## A, version 3: fail, on one cell of 32

A cell that was noisy the first time shows its quiet repeat. Every run in the table was quiet, and every
log likelihood agrees to 1 part in 10^12. Savings are the median over 24 paired draws, so they need not match the
ratio of the two medians.

| Cell | Independent draws, memo off | slowest draw | Walk, memo on | slowest draw |
|---|---:|---:|---:|---:|
| imaging delaunay | 878 → 440 ms, **49.9%** | 1% slower | 367 → 302 ms, **19.3%** | 12% slower |
| imaging delaunay nn | 910 → 465 ms, **47.2%** | 10% faster | 327 → 328 ms, **-0.0%** | 68% slower |
| imaging rectangular | 335 → 317 ms, **4.1%** | 4% slower | 243 → 244 ms, **-0.2%** | 5% slower |
| interferometer delaunay | 309 → 237 ms, **14.6%** | -0% faster | 208 → 209 ms, **-0.2%** | 14% slower |
| interferometer rectangular | 235 → 217 ms, **7.2%** | 21% slower | 188 → 183 ms, **1.1%** | 9% slower |
| datacube delaunay | 927 → 751 ms, **12.1%** | 1% faster | 529 → 550 ms, **-3.9%** | 7% slower |
| multi dataset delaunay | 2,634 → 1,465 ms, **39.6%** | 1% slower | 1,269 → 1,081 ms, **15.6%** | 4% faster |
| group delaunay | 846 → 695 ms, **10.9%** | 2% slower | 699 → 649 ms, **4.7%** | 7% slower |
| group rectangular | 774 → 671 ms, **7.5%** | 14% slower | 636 → 615 ms, **2.4%** | 3% slower |
| group mge | 195 → 196 ms, **0.6%** | 8% slower | 204 → 203 ms, **0.0%** | 6% slower |
| multi galaxy delaunay | 844 → 574 ms, **28.3%** | 57% slower | 650 → 516 ms, **17.7%** | 6% slower |
| multi galaxy rectangular | 612 → 517 ms, **13.2%** | 19% slower | 443 → 437 ms, **1.3%** | 6% slower |
| multi galaxy mge | 139 → 140 ms, **-0.5%** | 4% slower | 137 → 138 ms, **-0.6%** | 3% slower |
| multi galaxy hard delaunay | 829 → 692 ms, **13.5%** | 10% slower | 803 → 599 ms, **25.7%** | 2% slower |
| multi galaxy hard rectangular | 816 → 758 ms, **3.8%** | 25% slower | 535 → 537 ms, **-0.6%** | 30% slower |
| multi galaxy hard mge | 203 → 204 ms, **-0.5%** | 3% slower | 208 → 208 ms, **0.7%** | 3% slower |

**Datacube Delaunay on the walk is 3.9% slower**, over the 3% limit, so by the rule the outcome is a fail.
The other 31 are at most 0.6% slower. Without the script's fault, version 2 was still 6.8% slower on
imaging rectangular and 4.1% on datacube in quiet repeats, so its fail stands.

**The datacube loss is not in the solver.** Its solves got 9 ms faster; the rest of the call got 30 ms
slower. On the same draws with glibc told not to return freed memory to the system
(`MALLOC_TRIM_THRESHOLD_` and `MALLOC_MMAP_THRESHOLD_` at 4 GB), the rest changed by -5 and -1 ms in two
runs and the call was 2.9% and 2.2% *faster*. So the new start changes which memory is freed when, and the
rest of the call pays to get it back. This was looked at after the result, so it explains the fail; it
does not overturn it.

## B, size: 20 is a reasonable limit from 440 to 4,000 values

Median solver time in ms over 6 draws from the sign start, memo off, by stopping limit:

| Source | Values solved for | Old start | 5 | 10 | 20 | 40 | 80 | 160 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Delaunay | 540 | 64 | 16 | 15 | 18 | 24 | 32 | 46 |
| Delaunay | 1,290 | 608 | 170 | 155 | 158 | 174 | 251 | 384 |
| Delaunay | 2,540 | 5,334 | 1,276 | 1,252 | 1,256 | 1,276 | 1,385 | 1,874 |
| Delaunay | 4,040 | 23,237 | 4,752 | 4,560 | 4,586 | 4,709 | 5,116 | 5,799 |
| Rectangular | 440 | 18 | 13 | 12 | 13 | 17 | 17 | 17 |
| Rectangular | 1,129 | 148 | 161 | 141 | 131 | 126 | 144 | 144 |
| Rectangular | 2,344 | 1,035 | 1,091 | 1,076 | 844 | 793 | 1,041 | 1,047 |
| Rectangular | 3,761 | 4,879 | 5,068 | 4,268 | 4,589 | 3,924 | 4,138 | 4,170 |

On Delaunay every limit up to 40 is close to the best and 2.7 to 5 times faster than the old start. On
rectangular meshes the gain is small, and 40 was a little better than 20 above 1,000 values. The machine
ran up to four of these at once, so compare along a row, not between rows.

## C, poor fits: fail, because of a fault that was there before

Of 180 models from the central 90% of every prior, two gave a different log likelihood: many-galaxy
Delaunay, by 1.1% and 0.6%. No start rejected a model that the other accepted.

**The cause is `fnnls_cholesky` itself.** It stops once its set has not changed for three steps, even when
a value it holds at zero would still improve the fit. On a nearly singular matrix that happens early, so
the answer depends on where it started. In both cases the old and the new start were both wrong.

**How often,** with PyAutoArray `main` (no block start), against `scipy.optimize.nnls` on the same systems:

| Models | Solves | Short of the best fit by over 1 log likelihood unit | Largest |
|---|---:|---:|---:|
| Central 90% of priors, 8 cells | 240 | **55** | 10,138 |
| Central 20% of priors, 2 cells | 80 | 0 | under 10^-11 |

It was found in all six imaging and galaxy cells with a Delaunay or rectangular source, and in neither the
interferometer nor the MGE cell. In the four cells checked, every affected model was a very poor
fit, 13th or worse of its 30 draws and tens of thousands below the best. A search would discard these
models anyway, so a finished fit is unlikely to have changed; that was not tested.

## D, slow draws: two kinds

From 624 quiet draws of version 3 (MGE cells left out): 67 were over 3% slower, 19 over 10%, 4 over 25%.

| Values wrong in the first guess | Draws | Median saving of the call | Over 10% slower |
|---|---:|---:|---:|
| 0 to 20 | 118 | 0.3% | 2 |
| 21 to 40 | 119 | 1.2% | 6 |
| 41 to 80 | 107 | 6.8% | 4 |
| 81 to 160 | 126 | 17.6% | 4 |
| 161 to 400 | 110 | 33.0% | 3 |
| over 400 | 44 | 46.4% | 0 |

- **Machine noise.** Some of the worst draws took the same steps with both starts, such as the 68% one.
- **A real loss.** On rectangular many-galaxy and group sources the block steps sometimes hardly helped, and
  `fnnls` then needed as many steps as before, or more (12 became 71 in one draw).

## Where this leaves #788

Not ready to merge. Version 3 is clearly better than version 2, and the large Delaunay savings hold on new
draws. Open: the memory effect on datacubes, the solver that stops early, and the parts that need the
laptop or RAL (threads, a replayed Nautilus run, a whole fit). Version 3 is a patch here and is not on #788.
Its `util` and `inversion` tests pass (2,014).
