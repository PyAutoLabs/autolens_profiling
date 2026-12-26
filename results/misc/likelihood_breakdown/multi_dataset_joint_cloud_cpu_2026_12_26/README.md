# Joint multi-dataset likelihoods: CPU pilots on a cloud machine, 2026-12-26

These runs size the draft RAL submits (`scripts/misc/campaigns/multi_dataset_joint.py`) and check that
each CPU route works on release 2026.12.25.1. **They are not reference timings**: a cloud machine is not
one of the catalogue's hosts, so Pulse lists these cells as not measured until the RAL rows exist.

Seconds per likelihood call:

| Likelihood | numba, 1 thread | JAX sparse, single call | JAX sparse, per call in a batch of 3 |
|---|---:|---:|---:|
| `delaunay_joint/euclid`: four exposures, one source | 1.42 | 2.90 | 2.05 |
| `delaunay_joint_colour/hst_f160w`, with colour regularization | 8.49 | 10.84 | 6.52 |
| the same, without it (`independent_bands`) | 2.21 | 2.73 | 2.74 |
| the same, with it and two exposures per band (`two_exposures`) | 10.50 | not run | not run |

numba is the median of 16 different models. JAX repeats one model, using up to 4 cores.

**The joint solve makes the difference.** Timed from the same matrices in the breakdowns:

| Route | With colour regularization | Without | Ratio |
|---|---:|---:|---:|
| numba | 7.72 s | 1.18 s | 6.6 |
| JAX sparse | 9.95 s | 1.88 s | 5.3 |

With numba, 7.12 s of the 7.72 s is the positive-only reconstruction.

**Correctness.** Every runtime row agrees with an independent NumPy dense evaluation of the same model,
to better than 1e-11 relative.

## Conditions

- Intel Xeon 2.10 GHz, 4 cores, 15 GB; JAX 0.12.2, numba 0.68.1; one run at a time.
- Light work (tests, file generation) shared the machine during some runs. The load average is in each row.
- Peak memory was 1.8 to 5.0 GB. The longest run took 404 s.
- The with and without rows draw different models, because the coupled model has two more parameters.
  The breakdown ratios do not have this problem.
- `autolens_version` in the rows reads 2026.8.17.1, the version string in the tagged source. The commits
  in `library_revisions` are those of tag 2026.12.25.1.

## Not run

The GPU routes, and the JAX dense route.
