# Does the numba curvature matrix need the PSF pairs that cannot change the answer?

Adaptation (experiment orchestrator) chose this itself on 2026-12-25, while testing
[the image-plane accumulator](adaptation_curvature_image_accumulator.md). The plan below was committed
after an exploratory look and before the runs that decide it.

## Plan, written before the deciding runs

**What prompted it.** In the group rectangular `euclid` likelihood, 71% of the 12.9 million stored PSF
pairs are smaller than 1e-16 of the largest one. An exploratory run that dropped them made the
curvature kernel about 180 ms -> 82 ms. Its whole-call timings were unreliable (see the other note), so
they are not evidence, and the draws they used are not reused here.

**Question.** Does dropping stored pairs below 1e-16 of the largest make the whole likelihood call
faster without changing the answer, and does it still help when the PSF is not a perfect Gaussian?

**Why the second half matters.** The simulated PSFs here are Gaussians, whose edges fall to 1e-88. A
real PSF has wings, so few or none of its pairs may be negligible.

**Experiment 1.** The library kernel with all pairs against the same kernel with the trimmed pairs: 20
new draws, one process, one thread, a fresh copy of the draw for every call, the order rotated.

**Experiment 2.** Count the pairs that survive the same cut, on the same mask and noise map, with a
Moffat PSF (beta 2.5 and 4.0, same full width at half maximum and kernel shape) in place of the
Gaussian. No timing.

**Decision rule.** Experiment 1, on the median over draws of the whole-call saving:

- **Yes:** at least 10% faster, and every log likelihood agrees to 1 part in 10^9.
- **No:** under 3% faster, slower, or a log likelihood outside that.
- **Unclear:** anything else.

A library change is proposed only if experiment 1 is a yes **and** at least one Moffat PSF loses 30% or
more of its pairs. Otherwise the gain belongs to simulated Gaussian PSFs, and this note is the result.

## Result: yes for the simulated Gaussian PSF, nothing to gain for a PSF with wings

**Experiment 1: yes.** Dropping the pairs makes the whole call **13.8%** faster at the median (716 ms ->
623 ms; middle half of the draws 12.0% to 15.8%). The kernel itself goes from 182 ms to 82 ms. The
largest change in log likelihood is 1.1 parts in 10^15.

**Experiment 2: no pairs to drop.**

| PSF | Pairs below the cut | Smallest pair / largest |
|---|---:|---:|
| Simulated Gaussian | 71.5% | 2e-90 |
| Moffat, beta 2.5 | 0% | 5e-12 |
| Moffat, beta 4.0 | 0% | 3e-15 |

**No library change is proposed**, because the rule needed a Moffat PSF to lose at least 30%. The gain
comes from the simulated PSF being a perfect Gaussian on a wide kernel (sigma 1.0 pixel, 21 x 21). It
would speed up benchmarks and simulated tests, but not fits to real data.

**What this does not cover.** Only one dataset was timed, and Moffat profiles stand in for a real PSF.
A looser cut would drop pairs from a real PSF too, but it would change the answer, so it is a separate
question that needs its own accuracy limit.

One timing run came before the committed one (15.3%, wide spread). It was discarded for the memo
problem described in [the first note](adaptation_curvature_image_accumulator.md), and the final run used
new draws. Script and result file are the same as for that note.
