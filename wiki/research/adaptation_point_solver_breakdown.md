# Where does the time go in the point-source and cluster likelihoods, and can the certified solver skip empty slots?

From `pyauto-brain adaptation suggest`: `speed-point-source-image-image-plane-cpu-step-0-ray-trace` and
`speed-cluster-image-plane-cpu-3-point-0-fitpositionsimagepairrepeatsol`. Both were held back, because the steps of
the committed breakdowns overlap: they add up to 1.9 and 29.5 calls. Both likelihoods are the image-plane ones on JAX
CPU, with the centre of each source solved for, and with the solver each cell uses today:

- **Point source:** the triangle solver. 100 by 100 grid of 0.2", precision 0.001", 5 free parameters.
- **Cluster:** the certified solver. 12 member galaxies and a halo, two sources, 11 free parameters.

A Nautilus search with its default settings sends 100 models in one call. That is "as a search calls them" here.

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
