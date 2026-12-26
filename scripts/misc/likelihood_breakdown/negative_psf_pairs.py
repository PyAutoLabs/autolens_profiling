"""
The numba sparse operator with a PSF that has negative values
=============================================================

The stored PSF precision operator keeps only pairs of image pixels whose value is above zero, so a PSF with
negative values loses some. This compares the log evidence with that operator to the dense route, for the
`euclid` PSF with oscillating wings of growing size added (`wiki/research/adaptation_curvature_tiles.md`).

    python scripts/misc/likelihood_breakdown/negative_psf_pairs.py
"""

from pathlib import Path

import autolens as al
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "ruff.toml").exists())


def main():
    folder = ROOT / "dataset" / "imaging" / "euclid"
    base = al.Imaging.from_fits(
        data_path=folder / "data.fits",
        noise_map_path=folder / "noise_map.fits",
        psf_path=folder / "psf.fits",
        pixel_scales=0.1,
    )
    psf = np.array(base.psf.kernel.native.array)
    y, x = np.indices(psf.shape) - psf.shape[0] // 2
    radius = np.hypot(y, x)
    mask = al.Mask2D.circular(shape_native=base.shape_native, pixel_scales=0.1, radius=2.5)

    lens = al.Galaxy(
        redshift=0.5, mass=al.mp.Isothermal(einstein_radius=1.6, ell_comps=(0.05, 0.0))
    )
    source = al.Galaxy(
        redshift=1.0,
        pixelization=al.Pixelization(
            mesh=al.mesh.RectangularUniform(shape=(20, 20)),
            regularization=al.reg.Constant(coefficient=1.0),
        ),
    )
    tracer = al.Tracer(galaxies=[lens, source])
    # "off", or the dense fit builds the sparse operator for itself.
    settings = al.Settings(use_positive_only_solver=False, lazy_sparse_operator="off")

    for wings in (0.0, 1.0e-5, 1.0e-4, 1.0e-3, 3.0e-3):
        kernel = psf + wings * psf.max() * np.cos(1.3 * radius) * (radius > 4.0)
        kernel = al.Array2D.no_mask(kernel / kernel.sum(), pixel_scales=0.1)
        dense = al.Imaging(
            data=base.data, noise_map=base.noise_map, psf=al.Convolver(kernel=kernel)
        ).apply_mask(mask=mask)
        evidence = [
            al.FitImaging(dataset=dataset, tracer=tracer, settings=settings).log_evidence
            for dataset in (dense, dense.apply_sparse_operator_cpu())
        ]
        print(
            f"wings {wings:.0e}: dense {evidence[0]:.4f}, pairs {evidence[1]:.4f}, "
            f"error {evidence[1] - evidence[0]:.4g}"
        )


if __name__ == "__main__":
    main()
