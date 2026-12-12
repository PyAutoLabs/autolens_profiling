# MACS J0416 image plane: scaling and per-family solves

## Scaling

`f01.json` is the image plane's one-family scaling run: the certified solver with fallback settings on the 136″ × 136″ MACS field. Lowering took 51.3 s and compilation 146.4 s, with a peak of 6.3 GB. The warm median is 803 ms (786–821 ms over 20 calls). The JAX log L matches NumPy to 1.3e-6, and the solve of family `1` completes with 3 images for 3 observed. The source-plane [family_scaling README](../../../../../../source_plane/macs_j0416/jax_cpu_na_fp64/local_laptop/experiments/family_scaling/README.md) has the full table, the extrapolation to 88 families and the producer, `measure.py`.

## Per-family solves at the published model

`solve_status.json` holds the eager NumPy image-plane fit of every one of the 88 families, with all 58 planes, at the published model. Each family's solve uses the fallback settings, and a flagged solve also records the library's own `fallback()` of those settings. `solve_status.py` produced it in 338 s and 1.3 GB, eagerly with no JIT. Run `python <path>/solve_status.py solve_status.json 480` from the repository root.

77 of the 88 families solve completely, and each of their log L values is finite.

11 families are flagged and their eager log L is NaN, so a JIT likelihood over all 88 families would be NaN at this model:

| Family | Images found for observed | Flagged by `fallback()` too |
|---|---|---|
| `12.3` | 4 for 2 | no |
| `12.6` | 4 for 2 | no |
| `14.1` | 7 for 6 | no |
| `14.2` | 7 for 3 | no |
| `16.1` | 6 for 3 | yes |
| `16.2` | 6 for 5 | yes |
| `19.1` | 4 for 3 | no |
| `19.2` | 4 for 2 | no |
| `19.3` | 6 for 3 | no |
| `23` | 4 for 2 | yes |
| `110` | 4 for 2 | no |

For 8 of the 11 families, the library's `fallback()` of the fallback settings would complete the solve. For `16.1`, `16.2` and `23` it would not.

Many complete families find 3 images where the catalogue lists 2. Those families' log L values are large and negative, for example −6904.6 for `210.4`. The model is the published best fit, whose Lenstool image-plane χ² is 278.6 over all images. The large values may come from how the fit pairs an extra predicted image with the observed ones. This was not investigated here.

An earlier one-family check reported family `1` as flagged and NaN. That came from a subset tracer without the normalisation plane, and the bug is now fixed.
