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
