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
