"""The MACS J0416 cluster fixture from the reviewed autolens_visualization gallery.

The complex cluster tier: Bergamini et al. (2022)'s published Lenstool model of MACS J0416.1-2403
(``best.par``: 222 dPIE potentials at z = 0.396, no scaling relation and no NFW) and its 88
spectroscopic families of 237 observed images (``obs_arcs.cat``) at 57 distinct source redshifts.

The catalogue files carry no licence, so they are never copied into this repository. They are
downloaded at run time from the authors' page into a gitignored cache (:data:`CACHE`) and checked
against the sha256 pins the gallery keeps (:data:`SHA256`). The reader is the gallery's
``scripts/cluster_macs_j0416/inputs.py`` ``load_model`` at :data:`GALLERY_REVISION`, ported here,
never imported across repositories: H0 = 70, Om0 = 0.3, every dPIE normalised to the highest
source redshift, positions in arcsec from the ``best.par`` reference (y north, x west).
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections import OrderedDict
from pathlib import Path
from tempfile import NamedTemporaryFile

DIRECTORY = Path(__file__).resolve().parent
#: The gitignored download cache (``dataset/cluster/`` is ignored, see ``.gitignore``).
CACHE = DIRECTORY.parent / "dataset" / "cluster" / "macs_j0416"
GALLERY_REVISION = "805d57e4fe45ebf11173b26b34a9ce268bb69b74"
GALLERY_SCRIPT = "scripts/cluster_macs_j0416/inputs.py"
BASE_URL = "https://www.fe.infn.it/astro/lensing/M0416_Bergamini22/"
INPUTS = ("best.par", "obs_arcs.cat", "chires.dat")
#: sha256 of each input, copied from the gallery's ``inputs.SOURCES`` at :data:`GALLERY_REVISION`.
SHA256 = {
    "best.par": "16df3edf1ccc5a1edc17205fbdaacd2f36b37f91102124afea2e96b75c98041f",
    "obs_arcs.cat": "bb70861cd29ab1b768755311375a633891d54cf2164207e54b7ad6d79732b60e",
    "chires.dat": "0af67a6765ba3af324243886bc32d513cd3d3718e746bcb3728f41f572bb0d53",
}

H0 = 70.0
OM0 = 0.3
N_LENSES = 222
N_FAMILIES = 88
N_IMAGES = 237
#: The gallery's field of view (x_min, x_max, y_min, y_max) in arcsec: every observed image.
FIELD = (-52.0, 63.0, -77.0, 38.0)
#: The number of free velocity dispersions: the four largest, by published value.
N_FREE_SIGMA = 4

#: The gallery's source-plane witness at the published model with analytically solved source
#: centres (``FitPositionsSourceSolved``): family 210.4's chi-squared and its 210.4c term.
WITNESS = {
    "family": "210.4",
    "chi_squared": 11.70,
    "image": "210.4c",
    "image_chi_squared": 9.49,
}


def recovery() -> str:
    return (
        f"Delete {CACHE} and rerun to download the catalogue again from {BASE_URL}; if the "
        f"checksum still differs, the authors changed the files and the pins in "
        f"macs_j0416_cluster/__init__.py need a reviewed update (macs_j0416_cluster/README.md)."
    )


def _verify(path: Path, name: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256[name]:
        raise ValueError(
            f"{path} does not match the pinned MACS J0416 {name} (sha256 {digest}). {recovery()}"
        )


def fetch(cache: Path | None = None) -> dict[str, Path]:
    """Each input's verified path in ``cache``, downloading any that is missing.

    A cached file whose sha256 differs from :data:`SHA256` stops with its path; a download is
    written to a temporary file and only moved into place once its checksum matches.
    """
    from urllib.request import urlopen

    cache = Path(cache) if cache is not None else CACHE
    paths = {}
    for name in INPUTS:
        path = cache / name
        if not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache, delete=False) as handle:
                temporary = Path(handle.name)
            try:
                with urlopen(BASE_URL + name, timeout=120) as response:
                    with temporary.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                _verify(temporary, name)
                temporary.replace(path)
            except OSError as exc:
                raise OSError(f"Cannot download {BASE_URL + name} to {path}: {exc}") from exc
            finally:
                temporary.unlink(missing_ok=True)
        _verify(path, name)
        paths[name] = path
    return paths


def parse(paths: dict[str, Path]) -> dict:
    """The gallery reader (``inputs.load_model``), ported: the ``best.par`` potentials, the
    families of ``obs_arcs.cat`` in file order and the ``chires.dat`` image coverage.

    Returns ``reference`` (RA, Dec of the frame origin), ``components`` (one dict of Lenstool
    keys per potential, in file order) and ``families`` (an ordered mapping of family id to its
    ``(image_id, y, x, sigma, z)`` rows, in ``obs_arcs.cat`` order). Raises ``ValueError`` on any
    row or coverage the gallery would reject.
    """
    import numpy as np

    text = Path(paths["best.par"]).read_text()
    ra0, dec0 = map(float, re.search(r"reference\s+3\s+([\d.]+)\s+([-\d.]+)", text).groups())
    families: OrderedDict[str, list] = OrderedDict()
    for line in Path(paths["obs_arcs.cat"]).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        ident, ra, dec, a, b, _, z, _ = line.split()
        match = re.fullmatch(r"(\d+(?:\.\d+)?)[a-z]", ident)
        if not match or float(a) != float(b):
            raise ValueError(f"Unexpected observed image: {line}")
        y = (float(dec) - dec0) * 3600
        x = -(float(ra) - ra0) * np.cos(np.deg2rad(dec0)) * 3600
        families.setdefault(match[1], []).append((ident, y, x, float(a), float(z)))
    components = []
    for block in re.findall(r"potentiel\s+\S+\s*\n(.*?)\bend\b", text, re.S):
        values = {
            row[0]: float(row[1]) for line in block.splitlines() if len(row := line.split()) == 2
        }
        if values["profil"] != 81:
            raise ValueError("Expected Lenstool dPIE profile 81")
        components.append(values)
    residuals = set()
    for line in Path(paths["chires.dat"]).read_text().splitlines():
        row = line.split()
        if len(row) == 13 and row[0].isdigit() and row[3] == "1":
            if row[1] in residuals:
                raise ValueError(f"Duplicate residual for {row[1]}")
            residuals.add(row[1])
    ids = [row[0] for rows in families.values() for row in rows]
    if (len(components), len(families), len(ids)) != (N_LENSES, N_FAMILIES, N_IMAGES) or set(
        ids
    ) != residuals:
        raise ValueError(
            f"Unexpected coverage: {len(components)} potentials, {len(families)} families, "
            f"{len(ids)} images (expected {N_LENSES}, {N_FAMILIES}, {N_IMAGES}, each image "
            "with a chires.dat residual)"
        )
    return {"reference": (ra0, dec0), "components": components, "families": families}


def source_redshift(families) -> float:
    """The normalisation redshift of every dPIE: the highest family redshift (all 88 families,
    so a family subset keeps the published lens model)."""
    return max(rows[0][4] for rows in families.values())


def dataset_name(family: str) -> str:
    """The point-profile name of a family (``210.4`` -> ``point_210_4``): a model path token."""
    return "point_" + family.replace(".", "_")


def cosmology():
    import autolens as al

    return al.cosmo.FlatLambdaCDM(H0=H0, Om0=OM0)


def _mass(row: dict, zmax: float):
    import autolens as al

    return al.mp.dPIEMass(
        centre=(row["y_centre"], row["x_centre"]),
        ellipticity=row["ellipticite"],
        angle_pos=row["angle_pos"],
        sigma=row["v_disp"],
        r_core=row["core_radius"],
        r_cut=row["cut_radius"],
        redshift_object=row["z_lens"],
        redshift_source=zmax,
        H0=H0,
        Om0=OM0,
    )


def lens_galaxies(components, zmax: float) -> list:
    """The 222 published dPIE galaxies (the gallery's ``load_model`` loop)."""
    import autolens as al

    return [al.Galaxy(redshift=row["z_lens"], mass=_mass(row, zmax)) for row in components]


def free_sigma_indices(components) -> list[int]:
    """The potentials whose dispersion is free: the :data:`N_FREE_SIGMA` largest ``v_disp``."""
    order = sorted(range(len(components)), key=lambda i: -components[i]["v_disp"])
    return sorted(order[:N_FREE_SIGMA])


def point_datasets(families, n_families: int | None = None) -> list:
    """One ``PointDataset`` per family, the first ``n_families`` in ``obs_arcs.cat`` order
    (all 88 when None). Names are :func:`dataset_name`; image ids are the catalogue's."""
    import autolens as al

    names = list(families)
    if n_families is not None:
        if not 1 <= n_families <= len(names):
            raise ValueError(f"n_families must be 1..{len(names)}, not {n_families}")
        names = names[:n_families]
    datasets = []
    for family in names:
        ids, y, x, sigma, z = zip(*families[family], strict=True)
        datasets.append(
            al.PointDataset(
                name=dataset_name(family),
                positions=list(zip(y, x)),
                positions_noise_map=list(sigma),
                redshift=z[0],
                image_ids=list(ids),
            )
        )
    return datasets


def gaussian(value):
    import autofit as af

    return af.GaussianPrior(mean=float(value), sigma=max(abs(float(value)) * 0.01, 0.01))


def lens_model(components, zmax: float):
    """The published model with the four largest dispersions free.

    Tight Gaussian priors (1 %) centre on the published ``v_disp`` of the
    :func:`free_sigma_indices` potentials; every other parameter of all 222 potentials is fixed,
    so the prior-median instance is the published model (4 free parameters).
    """
    import autofit as af
    import autolens as al

    free = set(free_sigma_indices(components))
    galaxies = {}
    for i, row in enumerate(components):
        mass = af.Model(
            al.mp.dPIEMass,
            centre=(row["y_centre"], row["x_centre"]),
            ellipticity=row["ellipticite"],
            angle_pos=row["angle_pos"],
            sigma=gaussian(row["v_disp"]) if i in free else row["v_disp"],
            r_core=row["core_radius"],
            r_cut=row["cut_radius"],
            redshift_object=row["z_lens"],
            redshift_source=zmax,
            H0=H0,
            Om0=OM0,
        )
        galaxies[f"lens_{i:03d}"] = af.Model(al.Galaxy, redshift=row["z_lens"], mass=mass)
    return af.Collection(galaxies=af.Collection(**galaxies))
