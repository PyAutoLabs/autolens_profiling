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

# Results, 2026-12-26: pass, with a modest saving

**About a quarter of the late solve is avoidable, which is 4 to 7% of the whole likelihood.** At least 28 ms of the
64 is the factorisation that has to stay.

| Imaging Delaunay, recorded search | Models | Median time saved |
|---|---:|---:|
| Late models, first set | 48 | 4.1% |
| Late models, second set | 48 | 6.7% |
| Whole search, first set | 64 | 6.8% |
| Whole search, second set | 64 | 7.3% |

**Every likelihood, 16 similar models each:**

| Likelihood | Saved | Likelihood | Saved |
|---|---:|---|---:|
| Interferometer Delaunay | 16.4% | Several-galaxy rectangular | 3.4% |
| Interferometer rectangular | 12.3% | Many-galaxy Delaunay | 2.7% |
| Imaging Delaunay | 5.8% | Group Delaunay | 2.0% |
| Several-galaxy Delaunay | 5.1% | Many-galaxy MGE | 1.0% |
| Imaging rectangular | 4.8% | Many-galaxy rectangular | 0.8% |
| Imaging Delaunay NN | 4.4% | Group rectangular | 0.2% |
| Datacube Delaunay | 4.3% | Group MGE | 0.1% |
| Two-dataset Delaunay | 4.0% | Several-galaxy MGE | -0.1% |

**Poor models:** imaging Delaunay 7.5% and imaging rectangular 3.5% faster. Many-galaxy Delaunay was 3.1% **slower**
at first, just over the limit. The one repeat the plan allows, on 24 new models, was 4.8% faster, so it passes.

- **The answer is the same.** Log likelihoods agree to 7 parts in 10^11 over the recorded search and 1 part in 10^14
  elsewhere. No model was rejected by either version.
- **The PyAutoArray tests pass** with the patch, which includes tests of its own: 3,500 passed, 8 skipped.

## What to do next

1. **Propose the patch as a PyAutoArray change.** The gain is small but costs nothing elsewhere.
2. **Then stop working on the solver for late models.** Nearly half of what is left in it is the one factorisation.

## Limits

- **The timings are noisy.** The noise check was 1.09 to 1.40, and the two late sets differ by 2.6 percentage
  points. Differences of 2 or 3% in the second table are not reliable.
- **The saved systems promised more.** They suggested 15 ms, or about 6% of a late model; the first late set gave 4%.
- **Exploring came first,** on models from the same search. The deciding late models are different ones.
- **One search, one thread, one cloud machine.** JAX and GPU fits do not use this solver.
