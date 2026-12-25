"""The Pandora (Abell 2744) fixture from the reviewed autolens_visualization gallery.

The three CSVs are the gallery's ``dataset/cluster/a2744`` inputs at :data:`GALLERY_REVISION`,
pinned by sha256 (:data:`SHA256`). The reference model is the gallery's fixed starting
configuration (``scripts/cluster_pandora/visualization.py`` at that revision): the CSV dPIE pair
and NFW host of ``mass.csv`` at their values, plus all 188 luminosity-scaled members with
sigma = 150 * L**0.25 km/s and r_cut = 5 * L**0.7 arcsec. The constants and the member logic are
copied from that script, never imported across repositories.
"""

from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
GALLERY_REVISION = "017c8673aba5a579b2cba3318a3d1bae34b9b595"
GALLERY_SCRIPT = "scripts/cluster_pandora/visualization.py"
GALLERY_DATASET = "dataset/cluster/a2744"
INPUTS = ("point_datasets.csv", "mass.csv", "scaling_galaxies.csv")
#: sha256 of each pinned input at :data:`GALLERY_REVISION`.
SHA256 = {
    "point_datasets.csv": "3b9ac6717cd6c947935f48595cd9e85ad06b48e10eed50d76e49de668efad012",
    "mass.csv": "9de04392411dd3baca6c814444c4562e499398a6e4802ea90a28d1265fb4ba6c",
    "scaling_galaxies.csv": "520a9410962b0511d3040e295f7ba0668611bbae7e3a4c0e3b7b92144197d55c",
}

# The gallery's member scaling relation (visualization.py, copied).
SIGMA_REF = 150.0
SIGMA_EXPONENT = 0.25
R_CUT_REF = 5.0
R_CUT_EXPONENT = 0.7
LENS_REDSHIFT = 0.308
H0 = 67.66
OM0 = 0.30966

#: The family sizes of ``point_datasets.csv`` (24 positions in seven families).
FAMILY_SIZES = {
    "point_0": 3,
    "point_1": 4,
    "point_2": 4,
    "point_3": 3,
    "point_4": 3,
    "point_5": 3,
    "point_6": 4,
}

#: The gallery's source-plane witness at the reference model with analytically solved source
#: centres (``FitPositionsSourceSolved``): ``point_6`` chi-squared and its largest image term.
#: The gallery reported 14234.79 and 6397.30. Since 2026-12-25 PyAutoGalaxy no longer rounds the
#: matter density in ``Ludlow16`` to 0.3089, which moves the halo by 5e-6 and gives these values.
WITNESS = {"family": "point_6", "chi_squared": 14234.82, "largest_image_chi_squared": 6397.07}


def cosmology():
    """The cosmology the gallery made this model with: PyAutoLens's default at the time. A mass in
    solar masses gives a slightly different NFW halo in the current default, so the tracers and
    analyses of this fixture are given it."""
    import autolens as al

    return al.cosmo.Planck15()


def gaussian(value):
    import autofit as af

    return af.GaussianPrior(mean=float(value), sigma=max(abs(float(value)) * 0.01, 0.01))


def main_galaxies(directory: Path = DIRECTORY) -> list:
    """The dPIE pair and NFW host of ``mass.csv``, read as the gallery reads them."""
    import autolens as al

    mass = al.galaxy_models_from_csv(file_path=Path(directory) / "mass.csv", family="mass")
    models = al.galaxy_af_models_from_csv_tables(mass)
    return [model.instance_from_prior_medians() for model in models.values()]


def member_galaxies(table, source_redshift: float, sigma_ref: float = SIGMA_REF) -> list:
    """The luminosity-scaled members (the gallery's loop, copied)."""
    import autolens as al

    galaxies = []
    for centre, luminosity in zip(table.centres, table.luminosities, strict=True):
        profile = al.mp.dPIEMassSph(
            centre=tuple(centre),
            sigma=sigma_ref * luminosity**SIGMA_EXPONENT,
            r_cut=R_CUT_REF * luminosity**R_CUT_EXPONENT,
            r_core=0.0,
            redshift_object=LENS_REDSHIFT,
            redshift_source=source_redshift,
            H0=H0,
            Om0=OM0,
        )
        galaxies.append(al.Galaxy(redshift=LENS_REDSHIFT, mass=profile))
    return galaxies


def lens_model(main, table, source_redshift: float):
    """Two free dPIE galaxies, the 188 members with one shared sigma_ref, and the NFW host.

    Tight Gaussian priors (1 %) centre on the gallery values, so the prior-median instance is the
    gallery's reference model: main-galaxy centres, dispersions and cut radii free, one shared
    member normalisation, a free host centre at fixed mass (as ``simple_cluster.lens_model``).
    """
    import autofit as af
    import autolens as al

    galaxies = {}
    *pair, host = main
    for i, galaxy in enumerate(pair):
        truth = galaxy.mass
        mass = af.Model(al.mp.dPIEMassSph)
        mass.redshift_object = truth.redshift_object
        mass.redshift_source = truth.redshift_source
        mass.H0, mass.Om0 = truth.H0, truth.Om0
        mass.r_core = truth.r_core
        mass.centre.centre_0 = gaussian(truth.centre[0])
        mass.centre.centre_1 = gaussian(truth.centre[1])
        mass.r_cut = gaussian(truth.r_cut)
        mass.sigma = gaussian(truth.sigma)
        galaxies[f"main_{i}"] = af.Model(al.Galaxy, redshift=galaxy.redshift, mass=mass)

    sigma_ref = gaussian(SIGMA_REF)
    for i, (centre, luminosity) in enumerate(zip(table.centres, table.luminosities, strict=True)):
        mass = af.Model(al.mp.dPIEMassSph)
        mass.redshift_object = LENS_REDSHIFT
        mass.redshift_source = source_redshift
        mass.H0, mass.Om0 = H0, OM0
        mass.r_core = 0.0
        mass.centre = tuple(float(v) for v in centre)
        mass.r_cut = R_CUT_REF * float(luminosity) ** R_CUT_EXPONENT
        mass.sigma = sigma_ref * float(luminosity) ** SIGMA_EXPONENT
        galaxies[f"scaling_{i}"] = af.Model(al.Galaxy, redshift=LENS_REDSHIFT, mass=mass)

    truth = host.dark
    dark = af.Model(
        al.mp.NFWMCRLudlowSph,
        mass_at_200=truth.mass_at_200,
        redshift_object=truth.redshift_object,
        redshift_source=truth.redshift_source,
    )
    dark.centre.centre_0 = gaussian(truth.centre[0])
    dark.centre.centre_1 = gaussian(truth.centre[1])
    galaxies["host_halo"] = af.Model(al.Galaxy, redshift=host.redshift, dark=dark)
    return af.Collection(galaxies=af.Collection(**galaxies))
