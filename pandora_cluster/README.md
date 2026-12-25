# Pandora cluster reference

Pandora (Abell 2744) is the intermediate cluster tier: 24 observed positions in seven spectroscopic families, at source redshifts from 1.688 to 5.662. Both cluster likelihoods run on it with `--instrument pandora`.

The three CSVs are copied unchanged from the [reviewed gallery fixture](https://github.com/PyAutoLabs/autolens_visualization/tree/017c8673aba5a579b2cba3318a3d1bae34b9b595/dataset/cluster/a2744). Their sha256 checksums are pinned in `__init__.py`, and a cell stops with the file's path if one is missing, edited or unreadable:

| File | Contents | sha256 |
|---|---|---|
| `point_datasets.csv` | 24 positions, families of 3, 4, 4, 3, 3, 3 and 4 images, 0.5″ noise | `3b9ac671…` |
| `mass.csv` | the dPIE pair and the NFW host | `9de04392…` |
| `scaling_galaxies.csv` | 188 member centres and luminosities | `520a9410…` |

## The reference model

The model is the gallery's fixed starting configuration from `scripts/cluster_pandora/visualization.py` at the same revision. The logic is copied here, not imported:

- **Main galaxies:** the two dPIE profiles and the NFW host of `mass.csv`, at their listed values.
- **Members:** all 188 galaxies, with sigma = 150 L^0.25 km/s, r_cut = 5 L^0.7″ and no core.
- **Sources:** one analytically solved centre per family.

For timing, the main-galaxy centres, dispersions and cut radii, the shared member normalisation and the host centre get tight Gaussian priors on these values. That gives 11 free parameters, and the prior medians reproduce the gallery model exactly.

## Gallery check

At the reference model, the source-plane chi-squared of `point_6` is 14,234.82. Its largest single-image term is 6,397.07. The gallery reported 14,234.79 and 6,397.30, which this fixture reproduced until PyAutoGalaxy stopped rounding the matter density in `Ludlow16` (2026-12-25). With the halo's earlier `kappa_s` and `scale_radius` it still gives them to the second decimal place. The largest term belongs to the first `point_6` row of `point_datasets.csv`, at (y, x) = (−35.79″, −16.41″). `scripts/misc/cells/test/test_pandora_cluster_fixture.py` keeps this check.

## Image counts with the certified solver

The image-plane likelihood forward-solves each family with `CertifiedPointSolver` on a 120″ × 120″ field. At the reference model, with each family's solved source centre:

| Family | Redshift | Observed | Predicted | Certified solve |
|---|---|---|---|---|
| `point_0` | 1.688 | 3 | 2 | complete |
| `point_1` | 1.887 | 4 | 5 | complete |
| `point_2` | 3.577 | 4 | 3 | complete |
| `point_3` | 2.017 | 3 | 5 | flagged (2 unresolved cells); fallback certifies 5 |
| `point_4` | 5.662 | 3 | 4 | flagged (2 unresolved cells); fallback certifies 4 |
| `point_5` | 5.284 | 3 | 5 | complete |
| `point_6` | 5.662 | 4 | 3 | complete |

The starting model is not a fit, so the predicted and observed counts differ. Outside JIT, a flagged solve is re-solved with the solver's fallback. Inside JIT, the solver fails closed and returns NaN, so the image-plane JIT log L is NaN at this model. That row's times are diagnostic only.
