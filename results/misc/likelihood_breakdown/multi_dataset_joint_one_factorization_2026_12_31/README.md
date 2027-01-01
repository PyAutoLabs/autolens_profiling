# Joint multi-dataset likelihoods: one factorization per solve, 2026-12-31

The positive-only solve took most of the time of the joint likelihoods in the
[pilots of 2026-12-26](../multi_dataset_joint_cloud_cpu_2026_12_26/README.md). PyAutoLabs/PyAutoArray#813 replaces its five to ten
factorizations by one. These rows compare the library before (`65e5e560`) and after (`69df2433`) it. **They are not reference
timings**: a cloud machine is not one of the catalogue's hosts.

## NumPy / numba, one thread

Seconds per likelihood call, the median of 16 models:

| Likelihood | Before | After | Speed-up | Largest change of log L, 20 models |
|---|---:|---:|---:|---:|
| `delaunay_joint_colour/hst_f160w`: two bands, colour regularization | 5.43 | 1.24 | 4.4 | 5e-8 |
| `delaunay_joint/euclid`: four exposures, one source | 0.829 | 0.714 | 1.16 | 2e-10 |
| the same, with the solver's memo on | 0.828 | 0.720 | 1.15 | 2e-10 |
| `imaging/delaunay/hst`: one image | 0.403 | 0.245 | 1.6 | 1e-10 |
| `imaging/rectangular/hst`: one image | 0.290 | 0.210 | 1.4 | 9e-10 |

## JAX on CPU

The default solver, `pdip`, is unchanged. These rows compare it with the opt-in `certified` solver, which #813 extends to light
profiles and to colour regularization. Seconds per likelihood call:

| Likelihood | `pdip`, alone | `certified`, alone | `pdip`, batch of 3 | `certified`, batch of 3 |
|---|---:|---:|---:|---:|
| `delaunay_joint_colour/hst_f160w` | 11.5 | 5.19 | 6.81 | 3.90 |
| `delaunay_joint/euclid` | 2.47 | 2.03 | 1.93 | 1.78 |

- The log likelihoods of the two solvers agree to 3e-11.
- For one model of the colour likelihood their gradients agree to 1e-11, relative, for all 21 parameters
  (measured in the same session; no file is kept).
- **No GPU was used.** A GPU favours large batches of simple steps, so the ratio there can be different.

## Likelihood checks

`properties/` holds the first [standard checks](../../../../scripts/misc/hazards/README.md) of both likelihoods, on numba:

| Check | `delaunay_joint` | `delaunay_joint_colour` |
|---|---|---|
| Repeatability | passed, no change at all | passed, no change at all |
| Finite over the prior | passed: 254 of 256 finite, 2 rejected by the model | **failed: 81 of 256 raise an exception** |
| Parameter limits | passed | **failed**: 4 of 56 raise an exception |
| Smoothness | **jumps** in 4 of 6 slices, spikes in 2 | **jumps** in 4 of 6 slices, spikes in 2 |

Smoothness is formally `inconclusive`, as no limit is agreed for this family. **Where compared, both problems were there before the new solver:**

- **Exceptions.** The matrix cannot be factorized, and a search draws another model instead. So the colour likelihood excludes about
  a third of its prior. 12 of these models were run with the library before #813, and all 12 fail there too.
  Studied on 2027-01-01: in 49 of the 81 one band cannot be solved alone either, which is
  [a known problem](../../../../wiki/research/adaptation_far_apart_coefficients.md) of single images. The other 32 were rounding
  errors of the joint solver where the second band is regularized far more strongly than the first. PyAutoLabs/PyAutoArray#814 fixes
  31 of them and 3 of the 49, so 47 of the 256 draws fail with it. It also corrects returned values, which were off by up to 0.89
  in log likelihood.
- **Jumps.** They are larger in the colour likelihood. The largest found:

  | Likelihood | Between models 8e-8 apart | 8e-6 apart |
  |---|---:|---:|
  | `delaunay_joint` | 0.67 | 7.4 |
  | `delaunay_joint_colour` | 23.7 | 177 |

  Each was also run along one other line with the library before #813. `delaunay_joint` (60 models) agrees to 4e-11 and its largest
  change between neighbours is 0.31 in both. `delaunay_joint_colour` (41 models) agrees to 1.3e-7 and its largest change is 21.8 in
  both, at the same place.

  Studied on 2027-01-01: 15 jumps were followed to two models at most 2e-11 apart, 10 of them in the colour likelihood. Each is one
  edge of the Delaunay triangulation which flips, and with the triangulation held none is larger than 2e-6. Near a good model the
  largest was 3.9 in the colour likelihood and 0.13 in the other.

The checks ran an earlier commit of the same branch, `a397548d`; the files name the commit which was checked out when they ended.
The solver was changed after it, in how it treats parameters in very different units and in the order of its factor. Of the prior
draws, 15 were run again with the final solver: the same 12 raise, and the other 3 have the same values.

## Conditions

- 4-core cloud container, 15 GB. One run at a time.
- numba: one thread, the scripts of the cells with `--standard-size`. The memo is off unless stated.
- JAX: `scripts/misc/likelihood_breakdown/multi_dataset_joint_solver.py`, one process per row, several cores. The medians are of 4
  single calls and 3 batches.
- `autolens_version` reads 2026.8.17.1, the version string in the source. The commits are in `library_revisions`.
