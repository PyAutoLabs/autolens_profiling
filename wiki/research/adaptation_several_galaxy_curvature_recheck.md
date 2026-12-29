# Is the curvature matrix of the several-galaxy Delaunay likelihood still worth work on CPU?

From `pyauto-brain adaptation suggest`: `speed-multi-galaxy-delaunay-cpu-curvature-matrix-f-numba`. The suggestion
rests on a breakdown of 2026-10-30, where the step took 208 of 1,020 ms on RAL (20%). [The tiles](adaptation_curvature_tiles.md)
of PyAutoArray#793 merged on 2026-12-26 and changed this step. [The rectangular cell](adaptation_numba_steps_rechecked.md)
was measured again on 2026-12-28.

## Plan, written before the deciding run

**Already known.** The tiles took 6.1% off this call and the step from 147 to 115 ms, in 12 draws on 2026-12-26, before
the merge of two solver changes and others. No new idea is looked for.

**Experiment.** `curvature_tiles.py --cell multi_galaxy_delaunay`, on PyAutoArray `main` (`b21e1045`): the whole
likelihood with the tiles (`new`) and with the pairwise kernel they replaced (`old`), on every draw, the order swapped
every draw, one core and one thread, solver memo off. 40 draws, seed 9300. Then the parts of the tiles kernel on 8 of
the draws.

**Question and rule.** Did the tiles already take 10% off the call? On the median saving over draws:

- **Yes:** at least 10%, the 95% interval above 3%, and every log likelihood within 1 part in 10^9.
- **No:** under 3%, or a log likelihood outside that.
- **Unclear:** anything else.

**Is it worth more work?** Reported beside the rule, not decided by it: the share of the step today, how much of it has
to go to take 10% off the call, and how much of it is the matrix product itself, which any dense route has to do.

**Prediction.** 6%, so "unclear", with the step at about 21% of the call. Nothing was piloted. Other jobs run on the
other cores. Stop after this one run, repeated once if the interval is wider than 6 percentage points.

**Added at 16:39 UTC, after the deciding run.** It gave 0.9% (-1.8 to 3.8%), which is "no" by the rule and less than the
6.1% of 2026-12-26. Its interval is narrow enough, so the plan asks for no repeat. One is run all the same (40 new
draws, seed 9310) to see if the difference is the busy machine. It is shown beside the deciding run and does not
replace it.
