# Can the numba curvature matrix be made faster by accumulating in the image plane?

Adaptation (experiment orchestrator) chose this itself on 2026-12-25, from
`pyauto-brain adaptation suggest`: `speed-group-rectangular-cpu-curvature-matrix-f-numba`. The plan
below was committed before any new code was timed.

## Plan, written before the first run

**Question.** Can the curvature matrix step be made faster in the group rectangular likelihood on
CPU, without changing the answer?

**What is known.** Earlier work replaced the direct loop with the current two-stage kernel, which adds
up each image pixel's PSF pairs in *source* space (PyAutoArray#508). It also ruled out the direct loop
and a "touched-index" version of that kernel (#275). None of it tried accumulating in *image* space.
On this machine the kernel takes about 185 ms of a call of about 1,000 ms. It reads 12.9 million
stored pixel pairs, and 97% of them follow the previous one in memory.

**Change.** For each source pixel, add the PSF rows of the image pixels it maps to into one
image-length vector, in contiguous blocks. Then scatter that vector once through the mappings into the
source pixel's row of `F`. The sum is the same, in a different order.

**First experiment.** Old and new kernel on the group rectangular `euclid` standard likelihood, in one
process, one thread: 20 pairs, a new model draw for each pair, the order swapped every pair, after two
draws to compile and warm up.

**Decision rule.** The median over pairs of the whole-call saving, as a share of the old call:

- **Yes:** at least 10% faster, and every log likelihood agrees to 1 part in 10^9. (The committed
  tolerance is 1 part in 10^4; this is stricter because only the order of the sum changes.)
- **No:** under 3% faster, slower, or a log likelihood outside that.
- **Unclear:** anything else.

**Stop** after the 20 pairs, or 30 minutes of running. The machine is a 4-core cloud container, so the
times are for comparing the two kernels only and are not reference speeds.
