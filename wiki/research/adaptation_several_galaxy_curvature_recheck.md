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

## Result: no, the tiles did not take 10% off, and the step is not worth more work

Run on 2026-12-29 between 16:37 and 16:39 UTC, with other work on the other cores.

| Run | Draws | Whole call, pairs | Whole call, tiles | Median saving | 95% interval | `F` step |
|---|---:|---:|---:|---:|---:|---:|
| **Deciding** (seed 9300) | 40 | 824 ms | 806 ms | **0.9%** | -1.8 to 3.8% | 213 -> 196 ms |
| Extra (seed 9310) | 40 | 586 ms | 568 ms | 2.4% | 1.2 to 4.8% | 158 -> 137 ms |
| 2026-12-26, for comparison | 12 | 584 ms | 544 ms | 6.1% | not recorded | 147 -> 115 ms |

The saving is under 3%, so by the rule the answer is **no**. All 80 draws used the tiles, and every log likelihood
agrees to 2 parts in 10^14.

**The step today is 24% of the call** in both runs. The tiles save about 20 ms per draw, 3% of the call. They saved
32 ms on a quieter machine three days ago. The deciding run was on a machine about 1.4 times slower than the other two,
and memory traffic from other jobs may cost the tiles more than the pairs. That is a guess and was not tested.

**Why it is not worth more work.** To take 10% off the call, the step must lose about 41% of its time. Its parts, on 8
draws of each run:

| Part of the tiles kernel | Deciding | Extra |
|---|---:|---:|
| Matrix product (BLAS) | 96 ms | 60 ms |
| Adding the tiles up | 36 ms | 24 ms |
| Blurring | 30 ms | 17 ms |
| Finding the source pixels of a tile | 4 ms | 3 ms |
| Lens light rows | 2 ms | 1 ms |

The matrix product alone is 44 to 49% of the step. If it stays, everything else in the step would have to become 3.8 to
5 times faster. Nine tile shapes were already tried on the rectangular cell and saved 2% at most.

**What this does not cover.** A quiet machine, RAL's CPUs, more than one thread, other pixel scales, and a search. The
2026-10-30 breakdown is not comparable: it is from another machine, and several other steps have changed since.

Script: `scripts/misc/likelihood_breakdown/curvature_tiles.py`. Results:
`results/misc/likelihood_breakdown/several_galaxy_curvature_recheck/`.
