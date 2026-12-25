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
