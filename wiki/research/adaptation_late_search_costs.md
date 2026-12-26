# What costs the time in the later models of a search?

Follows [adaptation_nnls_nautilus.md](adaptation_nnls_nautilus.md): the solver's better start saves nothing
after the first 22,000 of 96,400 models. The human asked on 2026-12-26 where the time goes there, and what to
speed up next. CPU only: imaging Delaunay, `euclid`, 1,280 source pixels, lens light as linear Gaussians.

## Found while exploring, before the deciding runs

Two exact changes, together about 48 of 288 ms per model:

- **`reuse`.** The evidence needs `log det(F + H)` of the source pixels. The library reads it off the
  solver's Cholesky factor, but not when the model has linear lens light: then it factorises the matrix again.
  The factor can still be used, by adding the ~70 pixels it lacks and removing the ~22 light profiles it has.
- **`layout`.** `log det H` scans a column-major matrix by row. Its transpose is the same matrix, row-major.

They are a patch, `results/misc/likelihood_breakdown/late_search_costs/log_det.patch`, not a library change.

## Plan, written before the deciding runs

1. **Costs.** Time per part, on 48 late models, with and without the changes.
2. **Late models.** Each change alone and both, on two separate sets of 48 late models.
3. **Every likelihood.** The 16 CPU cells of the earlier pages, 16 similar models each (1% steps, seed 7000).
4. **The answer on poor models.** 40 models from the central 90% of the priors (seed 7100) on imaging Delaunay,
   imaging rectangular and many-galaxy Delaunay.

**A change is worth proposing for the library if** it saves more than 3% at the median on both sets of late
models, no likelihood is more than 3% slower at the median, every log likelihood agrees with `main` to 1 part in
10^9, the same models are rejected, and the PyAutoArray tests pass.

A cell over a limit is repeated once, alone on the machine, with 24 models (seed 7200); the repeat decides.

Script: `scripts/misc/likelihood_breakdown/late_search_costs.py`.

# Results, 2026-12-26: both changes pass

**The two determinants are the best next target.** They take 81 of 285 ms per late model, and 55 ms of that is
avoidable without changing the answer.

| Part, ms per late model | `main` | Both changes |
|---|---:|---:|
| Positive-only solve, including its start | 61 | 64 |
| Curvature matrix, source block | 45 | 46 |
| `log det(F + H)` | 41 | 9 |
| `log det H` | 40 | 17 |
| Lens light images and their PSF | 28 | 29 |
| Curvature matrix, lens light blocks | 15 | 15 |
| Everything else | 54 | 55 |
| **Whole likelihood** | **285** | **236** |

**Late models, median time saved:**

| Models | `reuse` | `layout` | Both |
|---|---:|---:|---:|
| First set of 48 | 11.2% | 7.6% | 18.7% |
| Second set of 48 | 11.2% | 8.0% | 19.7% |

**Every likelihood, 16 similar models each, median time saved with both:**

| Likelihood | Both | Likelihood | Both |
|---|---:|---|---:|
| Imaging Delaunay | 17.1% | Many-galaxy rectangular | 1.0% |
| Imaging Delaunay NN | 14.9% | Several-galaxy rectangular | 1.3% |
| Two-dataset Delaunay | 11.7% | Group MGE | 0.5% |
| Group Delaunay | 8.8% | Several-galaxy MGE | 0.4% |
| Many-galaxy Delaunay | 7.5% | Many-galaxy MGE | 0.1% |
| Imaging rectangular | 6.0% | Interferometer rectangular | 0.1% |
| Group rectangular | 5.1% | Interferometer Delaunay | -0.9% |
| Several-galaxy Delaunay | 2.8% | Datacube Delaunay | -1.6% |

No single change is more than 1.9% slower at the median anywhere, so no cell was repeated.

- **The answer is the same.** Log likelihoods agree to 8 parts in 10^12 on late models and 5 parts in 10^14 on
  the 120 poor ones. No model was rejected by either version.
- **The PyAutoArray tests pass** with the patch: 3,448 passed, 8 skipped. They do not test the new function
  directly; a library change needs tests of its own.

## What to do next

1. **Propose the patch as a PyAutoArray change,** with tests of the new determinant.
2. **Then the positive-only solve,** the largest cost left at about 64 of 236 ms. Nothing here shows how much
   of it is avoidable.
3. The source block of the curvature matrix has had several rounds of work already (`numba_curvature_matrix_f_split`).

## Limits

- **Exploring came first.** The changes were found on models of the same search; the rules were committed
  before the deciding runs, which include some of the same models.
- **The 16 likelihoods and the poor models ran two at a time,** the late models alone. The plan set no noise
  limit. The noise check was 1.35 and 1.36 on the late models, and up to 1.80 on the others, so differences of a
  few percent in the second table are not reliable.
- **One search, one thread, one cloud machine.** JAX and GPU fits do not use this code path.
