# MACS J0416 cluster reference

MACS J0416.1-2403 is the complex cluster tier: 237 observed images in 88 spectroscopic families, at 57 distinct source redshifts from 0.940 to 6.629. With the lens plane, a fit traces through 58 planes. Both cluster likelihoods run on it with `--instrument macs_j0416`.

## Inputs

The model and catalogue are Bergamini et al. (2022)'s, from the [authors' page](https://www.fe.infn.it/astro/lensing/M0416_Bergamini22/). The files state no licence, so this repository does not copy them. The first run downloads them into `dataset/cluster/macs_j0416/`, which git ignores, and checks each against the sha256 pinned in `__init__.py`. These are the pins the [reviewed gallery](https://github.com/PyAutoLabs/autolens_visualization/blob/805d57e4fe45ebf11173b26b34a9ce268bb69b74/scripts/cluster_macs_j0416/inputs.py) uses:

| File | Contents | sha256 |
|---|---|---|
| `best.par` | the published Lenstool model: 222 dPIE potentials at z = 0.396 | `16df3edf…` |
| `obs_arcs.cat` | the 237 observed images, 0.3734″ position errors | `bb70861c…` |
| `chires.dat` | the published residual of every image (checked for coverage only) | `0af67a67…` |

If a cached file is edited or a download differs, the cell stops with the file's path. Delete the cache folder and run again. If the checksum still differs, the authors have changed the files, and the pins need a reviewed update.

The FITS mosaic the gallery draws on is not needed for the likelihoods and is never downloaded here.

## The reference model

The reader is ported from the gallery's `inputs.load_model` at the revision above, not imported:

- **Lenses:** all 222 potentials of `best.par` as elliptical `dPIEMass` profiles with their published centres, ellipticities, angles, core and cut radii and dispersions. There is no scaling relation and no NFW halo.
- **Normalisation:** every profile is normalised to z = 6.629, the highest family redshift over all 88 families, with H0 = 70 and Om0 = 0.3. The tracer and every `AnalysisPoint` use the same cosmology.
- **Frame:** positions are arcsec from the `best.par` reference, y north and x west.
- **Sources:** one analytically solved centre per family (`PointSolved`). A family `210.4` is named `point_210_4`.

For timing, the four largest dispersions (potentials 0, 1, 3 and 6: 615, 466, 707 and 433 km/s) get tight Gaussian priors (1 %) on their published values. Everything else is fixed. That gives 4 free parameters, and the prior medians reproduce the published model.

## Family subsets

`--cluster-families N` fits the first N families in `obs_arcs.cat` order (families 1, 2.1, 2.2, 3, 4, 5.1, … ). The lens model and its normalisation do not change. Multi-plane tracing scales each deflection relative to the last plane, so when the subset's highest family lies below z = 6.629, an empty galaxy at z = 6.629 is kept as the last plane. Each fitted family then traces exactly as it does in the full 88-family model. The family-scaling pilot uses this to measure how compile time, memory and per-call time grow with the number of families.

## Gallery check

At the reference model, the source-plane chi-squared of family 210.4 is 11.70, and image 210.4c contributes 9.49. Both match the gallery's figures to the second decimal place. `scripts/misc/cells/test/test_macs_j0416_cluster_fixture.py` keeps this check. It downloads the catalogue on first use and skips only when the download itself fails.

## Image-plane solver field

The gallery field spans x −52″ to 63″ and y −77″ to 38″, off the frame origin. The image-plane solver uses a 136″ × 136″ box centred on (y, x) = (−19.5″, 5.5″). That covers the field with a 10.5″ margin on every side.
