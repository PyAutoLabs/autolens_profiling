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

Patch: `results/misc/nnls_block_start/version_1.patch`.
