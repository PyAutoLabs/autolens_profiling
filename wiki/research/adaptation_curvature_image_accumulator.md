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

## Result: unclear, about 6% faster

| 20 draws, one thread | Library kernel | Image-plane kernel |
|---|---:|---:|
| Curvature kernel, median | 182 ms | 140 ms |
| Whole call, median | 716 ms | 680 ms |

The median whole-call saving is **6.0%** (middle half of the draws: 5.0% to 7.3%). The largest change in
log likelihood is 1.3 parts in 10^15. By the rule above that is **unclear**: a real gain, but smaller
than the 10% asked for. No library change is proposed.

**Why it isn't bigger.** Adding the PSF rows takes about 104 ms by itself. It touches six times as many
numbers as the current kernel, because each image pixel maps to about six source pixels, so contiguous
memory access wins back only part of that. Any faster version has to touch fewer stored pairs, which is
what [the follow-up](adaptation_psf_precision_trim.md) tests.

**The first three runs were discarded.** They gave 4.0%, 5.8% and 6.3%, but single draws ranged from 12%
slower to 21% faster. The library remembers deflections and operated light matrices by parameter value,
so whichever kernel saw a draw second was about 120 ms quicker. Copying the model does not avoid this;
the memos have to be emptied before each call. Any paired test that evaluates one draw twice has the
same problem. The final run used draws that none of the others had used.

Script: `scripts/misc/likelihood_breakdown/curvature_kernel_candidates.py --skip 84`. Result:
`results/misc/likelihood_breakdown/curvature_kernel_candidates/group_rectangular_euclid.json`.
