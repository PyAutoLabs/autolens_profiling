# Colour-regularized joint likelihood against the number of bands, 2027-01-01

The colour regularization usually ties every band to the next one only. PyAutoLabs/PyAutoArray#815 (`6b0a9620`) uses this to solve
one band at a time, where the library before it (`6c57b660`) factorizes all bands as one matrix. These rows compare the two. **They are not reference timings**: a cloud machine is not one of the catalogue's hosts.

## Time per likelihood

Seconds, NumPy / numba on one thread. The median of 5 models (3 for six bands before, 1 for nine bands before):

| Bands | Before | After | Speed-up | Largest change of log L | Peak memory, GB |
|---:|---:|---:|---:|---:|---|
| 2 | 1.37 | 0.86 | 1.6 | 3e-9 | 1.3 to 1.0 |
| 3 | 3.15 | 1.51 | 2.1 | 3e-9 | 2.2 to 1.3 |
| 4 | 7.29 | 2.09 | 3.5 | 8e-9 | 3.4 to 1.5 |
| 6 | 17.6 | 3.72 | 4.7 | 5e-9 | 6.7 to 2.5 |
| 9 | crash; 42.3 | 8.24 | 5.1 | 3e-8 | 11.9 to 4.6 |

**Nine bands crash the library before the change.** `np.linalg.cholesky` ends the process with a segmentation fault for matrices of
more than about 10000 rows, with the OpenBLAS 0.3.34 of NumPy 2.5.5 on one thread. The 42.3 s are those of the new library with
`--dense`, which factorizes matrices of this size with SciPy.

## Models far from the best fit

`bands_3_coefficients_from_prior.json` holds 24 models of three bands near the true lens, whose seven regularization coefficients are
drawn from their whole prior. A search meets such models at its start. The median falls from 13.0 s to 4.1 s and the sum from 277 s
to 175 s.

| Models | Number | Before | After |
|---|---:|---|---|
| At least 20% faster | 12 | median 11.7 s | median 2.0 s |
| Solved by the old route, because the new one is not accurate enough | 4 | 13 to 19 s | 13 to 20 s |
| Raise an exception, in both | 8 | 5 to 22 s | 5 to 23 s |

- The log likelihoods of the four models with a good fit change by at most 1.1e-6, and those of the other twelve by at most 3.1e-5.
- The eight exceptions are a matrix which cannot be factorized, as in
  [the prior draws of two bands](../multi_dataset_joint_one_factorization_2026_12_31/README.md#likelihood-checks).

## Where nothing changes

- JAX: its route is not changed, and no GPU was used.
- Couplings which are not a chain, for example every band with the first one.
- Likelihoods without colour regularization.

## Conditions

- `scripts/misc/likelihood_breakdown/multi_dataset_joint_bands.py`, one run at a time on a 4-core cloud container with 15 GB.
- The first band is the HST cell of the catalogue. The others alternate between the WFC3/IR F160W and HST ACS instruments, with the
  same lens and source and other intensities. Each band has 1280 source pixels, 30 of them at the edge.
- #815 later changed how the rounding error is estimated. Two and six bands were timed again with its commit `fe8d0538`: 0.84 s and
  3.78 s, with identical log likelihoods.
- `autolens_version` reads 2026.8.17.1, the version string in the source. The commits are in `library_revisions`.
