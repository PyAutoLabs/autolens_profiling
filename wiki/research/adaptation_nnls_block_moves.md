# How much of the late solve is avoidable?

Follows [adaptation_late_search_costs.md](adaptation_late_search_costs.md): after PyAutoArray#794 the
positive-only solve is the largest cost of a late model, about 64 of 236 ms. The human asked for this on
2026-12-26. CPU only.

## Found while exploring, on 34 saved systems

- **Half cannot be avoided.** One factorisation of a 1,235 x 1,235 matrix, with the copy it needs, takes about
  28 ms. The solve needs it, and the evidence reuses it.
- **The rest is mostly one-at-a-time correction.** The start leaves 4 to 39 wrong values. `fnnls_cholesky`
  corrects one per step, 9 steps on average, and each step solves the whole system again (about 3 ms).

**Change.** Correct all wrong values in one step and update the factor for all of them together. Repeat until
none is wrong, the count has failed to fall three times, or after 20 rounds. The one-at-a-time solver then still
runs and decides the answer. On the saved systems the late solve fell from 65 to 50 ms and the solutions agreed
to 1 part in 10^12.

**Already tried.** A block solver in NumPy lost to `fnnls` (PyAutoArray#566), but it made a new factorisation in
every round. This updates the one it has.

**Dropped.** Handing over earlier, at 60 wrong values instead of 20 or 40, saved another 3 ms at most.

## Plan, written before the deciding runs

One thread, `main` (`a5d4f5e2`) against the patch, order swapped at every model, alone on the machine.

1. **Late models.** Two sets of 48 after model 22,000 of the recorded search.
2. **The whole search.** Two sets of 64 spread evenly over all 96,400 models.
3. **Every likelihood.** The 16 CPU cells, 16 similar models each (1% steps, seed 7300).
4. **The answer on poor models.** 40 models from the central 90% of the priors (seed 7400) on imaging Delaunay,
   imaging rectangular and many-galaxy Delaunay.

**The change is worth proposing for the library if** it saves more than 3% of the whole likelihood at the median on
both sets of late models, no likelihood is more than 3% slower at the median, every log likelihood agrees with
`main` to 1 part in 10^9, the same models are rejected, and the PyAutoArray tests pass.

A cell over the 3% limit is repeated once with 24 models (seed 7500); the repeat decides.

Script: `scripts/misc/likelihood_breakdown/nnls_block_moves.py`.
