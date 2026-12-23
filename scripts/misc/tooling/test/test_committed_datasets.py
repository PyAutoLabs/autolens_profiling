"""The committed imaging datasets load with the repository's config.

They predate the FITS card with which PyAutoArray records the row order of a file, so the library
refuses them unless ``config/general.yaml`` says that their rows are read as stored.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("name", ["hst", "source_complex"])
def test_committed_imaging_dataset_loads(name):
    al = pytest.importorskip("autolens")
    fits = pytest.importorskip("astropy.io.fits")

    path = ROOT / "dataset" / "imaging" / name
    dataset = al.Imaging.from_fits(
        data_path=path / "data.fits",
        noise_map_path=path / "noise_map.fits",
        psf_path=path / "psf.fits",
        pixel_scales=0.05,
    )

    stored = fits.getdata(path / "data.fits")
    assert (dataset.data.native.array == stored).all()
