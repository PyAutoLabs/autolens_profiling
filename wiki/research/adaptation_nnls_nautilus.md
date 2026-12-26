# Does the block start save time in a real Nautilus search?

Follows [adaptation_nnls_tolerance.md](adaptation_nnls_tolerance.md). There, PyAutoLabs/PyAutoArray#788 saved
26% on unrelated imaging Delaunay models but only 5% on very similar ones. A search sends something in
between, so only a search can say what it saves. The human asked for this on 2026-12-25.

## Plan, written before the first run

**Likelihood:** the imaging Delaunay production cell (`euclid`, 1,280 source pixels), 16 free parameters:
lens bulge, mass, shear and the regularization. CPU only.

**Test 1, two whole searches.** Nautilus with PyAutoFit's settings, 150 live points, seed 1, run to its
normal stop. One uses PyAutoArray `main` (`1b9f8f82`, with the threshold fix), one uses #788 (`291e18b6`).
They run side by side with two cores each, so that both see the same machine.

- **Same answer:** log evidence within 0.5, and every parameter mean within 0.5 of its posterior width.
- **Time:** compared by the summed time inside the likelihood, and by wall time.

**Test 2, replay.** 16 blocks of 8 consecutive models, spread evenly over the `main` search, alone on the
machine with one thread. Each model is timed with `main`'s start, the block start, and the block start
without memory, in rotating order. Repeated once on other blocks.

**Decision.** #788 passes this check if both searches give the same answer, no log likelihood in the
replays differs by more than 1 part in 10^9, and it saves more than 3% of the total time in both replays.
It fails if the answer differs or either replay is more than 3% slower. Anything else is unclear.

A replay with a noisy reference (90th over 10th percentile above 1.3) is run again.

Script: `scripts/misc/likelihood_breakdown/nnls_nautilus_search.py`.

# Results, 2026-12-26: pass, but the saving is early in the search

#788 was merged by the human's decision while this ran, on the first part of the evidence below.

**It saves 13 to 14% of the likelihood time over the whole search.** The search finished normally after
96,400 models. All 32 blocks together, timed twice on the same models:

| Timing run | Block start | Block start, no memory |
|---|---:|---:|
| Offset 0.25 | 17.0%, repeat 18.1% | -9.8%, repeat -8.5% |
| Offset 0.75 | 8.0%, repeat 8.4% | -27.1%, repeat -27.0% |
| Both | **12.9%, repeat 13.7%** | -17.6%, repeat -16.9% |

**Where the saving is** (block start with memory, first runs):

| Models | Saving in each block |
|---|---|
| 1 to 8,000 | 44 to 57% |
| 10,000 | 16% |
| 13,000 to 20,000 | -3 to 5% |
| After 22,000 | -6 to 11%, 1% in total |

- **Early models are unlike each other,** so the solver's memory is a poor guess and the block start helps.
  Later ones are alike and the memory is already good. No late stretch is clearly slower.
- **Keep the memory.** Without it, models after 22,000 take 41 to 46% longer. This answers the question the
  previous page left open.
- **A shorter search gains more, a longer one less.** Three quarters of the search has no gain.

**The answer is the same.**

- Old and new code tried the same first 45,000 models, one for one, and their log likelihoods agree to
  4 parts in 10^11. Both rejected the same 8 models.
- In the replays, spread over the whole search, they also agree to 4 parts in 10^11.

## What did not go to plan

- **Only the search with #788 ran to its end.** The one with `main` was stopped at 45,000 models. Up to there
  the two were identical, so finishing it would have repeated the same models. "Same log evidence" is
  therefore inferred, not measured.
- **The container restarted once** and the searches were resumed from their saved models. Total wall time was
  lost and is not reported.
- **Times recorded by the two searches are not used for the result.** Other work ran on the machine at the
  time. They wrongly suggested that #788 was 9 to 17% slower between 30,000 and 40,000 models. The replays,
  alone on the machine, show no difference there.
- **The noise check was over its limit** in every replay (1.34 to 1.37 against 1.3), so both were repeated as
  planned. The repeats agree to about one percentage point.

## Not tested

Other likelihoods inside a search, more live points, more threads, and other machines.
