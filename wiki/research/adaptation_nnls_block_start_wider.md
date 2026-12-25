# Does the CPU block start help on every likelihood, or only where it was first tested?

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

Script: `scripts/misc/likelihood_breakdown/nnls_block_start_wider.py`.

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
