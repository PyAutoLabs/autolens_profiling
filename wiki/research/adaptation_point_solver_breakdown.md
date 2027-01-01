# Where does the time go in the point-source and cluster likelihoods, and can the certified solver skip empty slots?

From `pyauto-brain adaptation suggest`: `speed-point-source-image-image-plane-cpu-step-0-ray-trace` and
`speed-cluster-image-plane-cpu-3-point-0-fitpositionsimagepairrepeatsol`. Both were held back, because the steps of
the committed breakdowns overlap: they add up to 1.9 and 29.5 calls. Both likelihoods are the image-plane ones on JAX
CPU, with the centre of each source solved for, and with the solver each cell uses today:

- **Point source:** the triangle solver. 100 by 100 grid of 0.2", precision 0.001", 5 free parameters.
- **Cluster:** the certified solver. 12 member galaxies and a halo, two sources, 11 free parameters.

A Nautilus search with its default settings sends 100 models in one call. That is "as a search calls them" here.

## Answer

1. **The breakdown** now has parts that do not overlap. For the 100-model calls of a search they add up to 0.94 calls for
   the cluster and 1.03 for the point source. A single point source model misses the limit (0.81), so by the letter of
   the rule the answer is **no**. The cluster spends half its time in the eight levels of the certified solver. The
   point source spends 42% on the ray trace of its first grid.
2. **The speed idea works: yes.** Running each level on its live cells first makes the cluster likelihood 39% faster for
   100 models and 32% for one. The images, flags and log likelihoods are the same.

## Plan, written before the deciding runs

**Question 1: a breakdown that can be used.** Run the whole compiled likelihood under the JAX profiler, which reports
the start and end of every kernel. Count each kernel's own time, without that of the kernels inside it, under the
library function it came from. The parts then cannot overlap. Both cells on today's `main`, 100 models and one
model, 10 and 20 draws, seed 8700. **Yes** if the parts add up to between 0.9 and 1.1 of the call as timed without the
profiler, and at most 5% of the time has no part. **No** otherwise.

**Question 2: can the largest avoidable part be 10% of the call cheaper?**

*Already known.* The weak-lensing change (PyAutoGalaxy#933) is in `main`, so the triangle solver's
magnifications already use its Hessian. It does not reach the certified solver, which has its own deflection code and
takes its distances as fixed numbers. The
[point source campaign](../campaigns/point_source_image/image_plane/point_source_cpu_campaign.md) found no
unexplained cost left in the triangle solver. The [certified solver](../campaigns/cluster/image_plane/certified_solver_profiling_ledger.md)
was never profiled by stage. So the idea is for the certified solver, and the point source likelihood does not change.

*The avoidable part.* The certified solver covers the field with triangles and keeps the ones that may hold an image.
It then splits them into four, eight times. JAX needs fixed shapes, so every level works on 128 slots. In pilots an
ordinary cluster model filled 3 to 26 of them, and a model of the seven-source cluster Pandora up to 48. The rest of
the work is on empty slots.

*Change,* in PyAutoLens, `search.py` of the certified solver. A level first runs on 32 slots. Only if they are too few,
for any model of the batch, does it run on all 128. The live cells always come first, so both give the same cells in
the same order. No setting, grid, precision or default changes, and the certificate is the same.

*Pilot,* seeds 1 and 2, not reused. Cluster, few draws each, on busy cores: about 18% off one model (from 15% slower to
33% faster, draw by draw), 33% off 100 models, 30% off a value and gradient, and the same log likelihoods to the last
digit. A first version ran the second pass without need and was slower. Pandora and the point source were not timed.

*Experiment.* The whole likelihood, old and new on every draw, the order swapped every draw. Both are compiled first.
Draws are from the central 20% of each prior. One core, 64-bit, the XLA flags of the RAL CPU rows. After the timing,
the images and the flag of every solve are compared between old and new. The gradient row has no such comparison: its
solves are those of the value.

- **Deciding,** cluster: 100 models per call, 20 draws; and one model, 40 draws, the median of 10 calls in a row for
  each. Seed 8710. The other rows with one model use that median too.
- **Checks,** seed 8720 (8711 for the second, which shares the compiled program of the first deciding row):
  - cluster, value and gradient, one model, 20 draws;
  - cluster, 100 models from the central 96% of each prior, 10 draws, as at the start of a search. One busy model
    makes the whole batch pay for both runs of a level;
  - Pandora, one model, 20 draws, and 10 models per call, 10 draws;
  - point source with the certified solver, one model, 20 draws, and 100 models per call, 10 draws.

*Decision rule,* on the median over draws of the whole-call saving:

- **Yes:** both deciding calls at least 10% faster, the 95% interval of each median above 3%, every log likelihood
  within 1 part in 10^9, the same images and flag for every solve that is compared, and no check more than 3% slower.
- **No:** a deciding call under 3% faster or slower, a value outside the limit, or an image or flag that differs.
- **Unclear:** anything else.

A check over the 3% limit is repeated once with twice the draws (seed 8730), and the repeat decides.

*Prediction.* Yes for the cluster: 25% off 100 models and 15% off one model. Pandora is the risk. Its busy models need
both runs of a level, and its batch may be slower than the 3% limit.

*Changed on 2026-12-29 at 16:15 UTC, before the other breakdown rows.* The first breakdown row, 100 cluster models,
added up to 1.32 calls. That fails the rule for question 1. The likely reasons are kernels on two threads at once, which
were both counted in full, and the profiled calls being timed after the others and not in turn. The script now divides
such time between the threads and takes the two kinds of call in turn. It also reports the share of time on several
threads, and in kernels that join two stages. The rule is the same. The first row is kept as
`breakdown_cluster_100_first_method.json`.

*Changed on 2026-12-29 at 16:50 UTC, after the four breakdown rows had run.* A kernel was counted under the part of its
last operation. That is wrong for the largest kernel of the point source call, about 30% of it. It is the ray trace of
the first grid, but it ends in a step of the next part. A kernel now counts under the part with the most arithmetic in
it. The four rows are run once more, same draws. The sum of the parts does not depend on this, so the first run still
decides question 1.

*Noise, limits and stop.* Other work runs on the other cores, so only the pairs are evidence, and these times are not
reference speeds. Stop when the rows are done, or at 17:20 UTC on 2026-12-29. Checks that do not fit are reported as
not run, and then the outcome is at most unclear.

## Result of question 1: no by the letter of the rule, but the calls a search makes can be used

Run on 2026-12-29, with other work on the other cores. The first run (16:24 to 16:28 UTC) decides. The second (17:02 to
17:05 UTC) has the better way of naming the parts, and the shares below are from it.

| Likelihood | Models per call | Call | Parts over call | Second run | Rule |
|---|---:|---:|---:|---:|---|
| Cluster, certified solver | 100 | 2.82 s | 0.94 | 0.98 | pass |
| Cluster, certified solver | 1 | 26.0 ms | 0.95 | 0.92 | pass |
| Point source, triangle solver | 100 | 0.32 s | 1.03 | 0.98 | pass |
| Point source, triangle solver | 1 | 2.9 ms | **0.81** | 0.79 | **fail** |

In all four rows the parts do not overlap, and no kernel is without a part. The last row fails because the parts miss a
fifth of a very short call. No kernel runs in that time, so it is probably the cost of starting the call and the gaps
between kernels. That was not measured.

**Cluster,** percent of the time in kernels:

| Part | 100 models | One model |
|---|---:|---:|
| **Eight levels, together** | **51** | **56** |
| - tests beside a galaxy centre | 21 | 28 |
| - error bounds | 14 | 15 |
| - distance to the source | 8 | 3 |
| - deflections | 7 | 9 |
| - sort and keep | 1 | 1 |
| **First grid, together** | **45** | **38** |
| - distance to the source | 16 | 13 |
| - error bounds | 13 | 10 |
| - deflections | 7 | 7 |
| - tests beside a galaxy centre | 7 | 7 |
| - sort and keep | 2 | 2 |
| Newton steps and the proof of each image | 4 | 4 |
| Everything else, with the chi squared | under 1 | 2 |

**Point source,** percent of the time in kernels:

| Part | 100 models | One model |
|---|---:|---:|
| First grid, ray trace | **42** | **43** |
| First grid, which triangles hold the source | 20 | 3 |
| Later steps, ray trace | 11 | 12 |
| Later steps, which triangles hold the source | 20 | 16 |
| Later steps, keep, add neighbours and split | 2 | 13 |
| Magnification filter, residual filter and chi squared | under 1 | 4 |
| Other | 5 | 11 |

So the held-back suggestion named the right step: the ray trace of the first grid is the largest part. It is one
deflection at each of about 11,900 grid points. Its cost is set by the grid, which is a separate task.

**How far to trust the parts.** XLA joins neighbouring operations into one kernel. Kernels in which the named part has
under 80% of the arithmetic hold 3 to 4% of the time, and 15% in the point source row with one model. One check comes
from outside: the change below removes three quarters of the slots in every level. If the levels are 51% of a 100-model
call, that is about 38% of the call. The measured saving is 39%.

**A guess that was wrong.** The very first row added up to 1.32 calls, and the plan suspected two threads at once. They
share under 1% of that row's time. The load on the machine changing between the two kinds of call is the likely cause,
since taking them in turn removed it.

## Result of question 2: yes

Run on 2026-12-29 between 16:13 and 16:59 UTC, with other work on the other cores. Every saving is the median over
draws, and every time is for one call.

| Call | Draws | Old | New | Median saving | 95% interval |
|---|---:|---:|---:|---:|---:|
| Cluster, 100 models (deciding) | 20 | 2.71 s | 1.62 s | **39.0%** | 38.3 to 43.9% |
| Cluster, one model (deciding) | 40 | 17.0 ms | 11.6 ms | **32.2%** | 31.3 to 32.5% |
| Cluster, value and gradient | 20 | 26.3 ms | 18.0 ms | 31.9% | 30.7 to 32.4% |
| Cluster, 100 models from 96% of the priors | 10 | 2.79 s | 1.62 s | 41.5% | 35.8 to 43.2% |
| Pandora, one model | 20 | 417 ms | 296 ms | 29.5% | 28.5 to 31.4% |
| Pandora, 10 models | 10 | 6.77 s | 4.82 s | 28.5% | 26.5 to 31.2% |
| Point source, certified solver, one model | 20 | 17.3 ms | 7.2 ms | 58.2% | 58.0 to 58.8% |
| Point source, certified solver, 100 models | 10 | 2.81 s | 1.91 s | 31.9% | 28.9 to 34.1% |

Both deciding calls pass 10% with intervals above 3%, and every check is faster. No row was repeated. Every log
likelihood and gradient is the same to the last digit. All 7,940 solves that were compared give the same images, 28,688
in total, at the same positions, with the same flag. One Pandora model was flagged, by both. By the rule the outcome
is **yes**.

**The prediction was too low.** It gave 25% and 15% for the cluster, and expected trouble from Pandora. Pandora's busy
models did not cost what was feared, in a batch of 10 or alone. A batch of 100 Pandora models was not timed.

**What it costs.** XLA compiles two copies of a level. Compile time went from between 28 and 58 s to between 30 and
60 s, at most 11 s more in any row. These are single timings on a busy machine.

**Library change.** Branch `shift/points` of PyAutoLens, one commit with tests, saved here as
`results/misc/likelihood_breakdown/point_solver_live_cells/point_solver_live_cells.patch`. It touches only
`autolens/point/solver/certified/search.py`. The search now also stops derivatives explicitly, because reverse mode
cannot pass its loop. The derivative was never taken through the search: it comes from the finish.
One line changed after the runs above: a level has at least one slot in its first run. Two existing tests force the
solver to 2 slots, and a quarter of that was none. With 128 slots the program is the same, so no row was repeated.

**What this does not cover.**

- GPUs. A second copy of a level, and a loop whose start depends on the data, may help less there or cost time. This
  should be timed before the change is relied on.
- RAL's CPUs, and calls with several threads.
- Clusters with more than 45 elliptical galaxies, which get 256 slots, and the fallback solver with 512.
- A whole search, and the memory in use.
- The point source likelihood as it is today. It uses the triangle solver, which this does not change. With the
  certified solver one model now takes 7 ms, against 3 ms with the triangle solver in the breakdown.

**What is left in the cluster call.** Most of it is now the first grid: 6,283 triangles for every model and source. The
choice of that grid is a separate task and was not touched.

Scripts: `point_solver_parts.py` and `point_solver_live_cells.py` in `scripts/misc/likelihood_breakdown/`. Results:
`results/misc/likelihood_breakdown/point_solver_live_cells/`.
