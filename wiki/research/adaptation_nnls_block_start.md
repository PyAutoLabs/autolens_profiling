# Can the CPU positive-only solve start from a better passive set?

Adaptation (experiment orchestrator) chose this itself on 2026-12-25, from
`pyauto-brain adaptation suggest`: `speed-imaging-delaunay-cpu-reconstruction-solve-blas`. The plan
below was committed after a pilot on 14 saved systems and before any run that decides it.

## Plan, written before the deciding runs

**Question.** Can the Delaunay imaging likelihood on CPU be made faster by giving the positive-only
solver a better starting set, without changing the answer?

**What is known.** `fnnls_cholesky` starts from the sign of the unconstrained solution. With the lens
light solved in the same system, that start is wrong for 44 to 737 of the 1,290 values (production
`euclid` cell, memo off), and the solver corrects one value per step, 31 to 749 steps. On this machine
the solve is about 70% of the call.

**What was already tried.** A full block solver in NumPy did not beat `fnnls`
([hardware campaign](../campaigns/imaging/fixed_lens_light_hardware_2026_09.md)). That was with fixed
lens light, where the sign start is already right to 4 values, so there was nothing to save. It has not
been tried where the start is poor.

**Change.** Before `fnnls` starts, swap every value on the wrong side at once and solve again, until 20
or fewer are wrong, the count has failed to fall three times, or 20 solves have been made. `fnnls` then runs
unchanged from that set, so it still decides the answer. The limit of 20 was picked on the 14 pilot
systems (solve 637 ms -> 220 ms at the median, none slower). Those draws are not reused.

**Deciding experiment.** Production Delaunay `euclid`, memo off, one thread: 20 new draws, each evaluated
with both starts, order swapped every draw, all memos emptied before every call.

**Must not get slower.** The same test, 10 draws each, on Delaunay `hst`, on group rectangular `euclid`,
and on Delaunay `euclid` with the solver's memo on (the library default; its entries are kept for each
kernel separately and only the other memos are emptied).

**Decision rule**, on the median over draws of the whole-call saving:

- **Yes:** at least 10% faster on the deciding cell, no other cell more than 3% slower, and every log
  likelihood agrees to 1 part in 10^9.
- **No:** under 3% faster on the deciding cell, slower, or a log likelihood outside that.
- **Unclear:** anything else.

**If yes:** a draft PR on PyAutoArray with the change, after its tests pass.

## Version 1: unclear, because one check failed

| Cell | Draws | Sign start | Block start | Median saving |
|---|---:|---:|---:|---:|
| Delaunay `euclid`, memo off (deciding) | 20 | 829 ms | 425 ms | **48.3%** |
| Delaunay `hst`, memo off | 10 | 1,050 ms | 750 ms | 26.4% |
| Group rectangular `euclid`, memo off | 10 | 751 ms | 678 ms | 7.3% |
| Delaunay `euclid`, **memo on** | 10 | 583 ms | 558 ms | **-5.0%** |

The savings are paired per draw, so they need not match the ratio of the two medians. Log likelihoods
agree to 2 parts in 10^14 everywhere, and all 20 deciding draws got faster. But with the memo on, 9 of 10
draws got slower, and the median passes the 3% limit. By the rule above version 1 is **unclear**.

**Likely cause.** After the first draw, both kernels start from the memo, so the only difference left is
the order in which the memo stores the set. Values that `fnnls` added last are cheap to remove and are
the likeliest to leave. The block start stores them in index order, where removing one costs more. This
was not tested on its own.

Patch: `results/misc/likelihood_breakdown/nnls_block_start/version_1/version_1.patch`.

## Version 2, planned before its deciding runs

**Change.** Improve the memo's seed in the same way as the sign start, and hand the last factorisation to
`fnnls` so it is not repeated. A memo seed with 40 or fewer wrong values is used as it is; the sign start
keeps its limit of 20. Both limits were picked on pilot draws (0 to 14, and walk steps 1 to 40).

**Experiments.** Same deciding cell and same rule as version 1, on draws nobody has used: 20 for the
deciding cell and 10 for each of the others, plus one new check.

- **Deciding:** Delaunay `euclid`, memo off, 20 draws.
- **Must not be more than 3% slower:** Delaunay `hst` and group rectangular `euclid` with the memo off;
  Delaunay `euclid` with the memo on; and Delaunay `euclid` with the memo on over a random walk, 1% of
  each prior per step, for 20 steps. The walk is what the memo was built for.

**Noise.** The pilot saw this shared machine slow down by up to 70%. A fixed factorisation is now timed
before every call. A run where its 90th percentile is more than 1.3 times its 10th does not count and is
repeated on new draws, at most twice. If a cell never gets a quiet run, the outcome is unclear.

## Version 2: yes

| Cell | Draws | Old | New | Median saving | Slowest draw |
|---|---:|---:|---:|---:|---:|
| Delaunay `euclid`, memo off (deciding) | 20 | 863 ms | 463 ms | **46.9%** | 11% slower |
| Delaunay `euclid`, memo on | 10 | 582 ms | 420 ms | 27.7% | 53% slower |
| Delaunay `euclid`, memo on, random walk | 20 | 439 ms | 305 ms | 28.0% | 4% slower |
| Delaunay `hst`, memo off | 10 | 1,299 ms | 960 ms | 33.2% | 10% faster |
| Group rectangular `euclid`, memo off | 10 | 839 ms | 687 ms | 8.0% | 7% slower |

Every cell passes, every run was quiet (90th over 10th percentile of the reference at most 1.10), and
log likelihoods agree to 4 parts in 10^15. The outcome is **yes**.

**Single draws can still be slower.** When a memo seed is only slightly wrong, the block step can cost
more than it saves. The worst case was one memo-on draw that took 53% longer.

**One change after these runs.** The library now returns an improved memo seed as indices rather than a
mask, because harnesses here use that to tell the two starts apart. Eight new draws with the final code
gave 46.1% (memo off) and 22.5% (memo on).

**What this does not cover.** One thread only, on a cloud container, so these are not reference speeds.
JAX uses a different solver and is unaffected. Interferometer and larger systems (over about 1,300
values) were not timed, and neither were the limits of 20 and 40 at other sizes.

Script: `scripts/misc/likelihood_breakdown/nnls_block_start.py`. Results and the library patch:
`results/misc/likelihood_breakdown/nnls_block_start/version_2/`.

Library change: PyAutoLabs/PyAutoArray#788, a draft PR. After the timings it also gained a fallback to the
original guess if a block step fails to factorise, which these runs never needed to test.
