"""The start_here.py Abell 2744 model, mirrored verbatim (composition + analysis), importable."""
from pathlib import Path
import autofit as af
import autolens as al

WS = Path("/home/jammy/Code/PyAutoLabs-wt/cluster-solver-grid-default/autolens_workspace")
dataset_path = WS / "dataset" / "cluster" / "a2744"


def build():
    dataset_list = al.list_from_csv(file_path=dataset_path / "point_datasets.csv")
    mass_table = al.galaxy_models_from_csv(file_path=dataset_path / "mass.csv", family="mass")
    point_table = al.galaxy_models_from_csv(file_path=dataset_path / "point.csv", family="point")
    scaling_table = al.galaxy_table_from_csv(file_path=dataset_path / "scaling_galaxies.csv")
    redshift_lens = 0.308
    source_redshifts = [dataset.redshift for dataset in dataset_list]
    galaxy_models = al.galaxy_af_models_from_csv_tables(mass_table, point_table)
    for name in ("lens_0", "lens_1"):
        galaxy_models[name].mass.sigma = af.UniformPrior(lower_limit=50.0, upper_limit=600.0)
        galaxy_models[name].mass.r_cut = af.UniformPrior(lower_limit=2.0, upper_limit=40.0)
        galaxy_models[name].mass.H0 = 67.66
        galaxy_models[name].mass.Om0 = 0.30966
    galaxy_models["host_halo"].dark.mass_at_200 = af.LogUniformPrior(lower_limit=10**14.5, upper_limit=10**16.0)
    for i, dataset in enumerate(dataset_list):
        setattr(galaxy_models[f"source_{i}"], f"point_{i}", af.Model(al.ps.PointSolved))
    scaling_sigma_ref = af.UniformPrior(lower_limit=0.0, upper_limit=300.0)
    a, gamma = 0.25, 0.2
    b = 1.0 + gamma - 2.0 * a
    scaling = []
    for centre, lum in zip(scaling_table.centres, scaling_table.luminosities):
        mass = af.Model(al.mp.dPIEMassSph)
        mass.centre = tuple(centre)
        mass.sigma = scaling_sigma_ref * lum**a
        mass.r_core = 0.0
        mass.r_cut = 5.0 * lum**b
        mass.redshift_object = redshift_lens
        mass.redshift_source = max(source_redshifts)
        mass.H0 = 67.66
        mass.Om0 = 0.30966
        scaling.append(af.Model(al.Galaxy, redshift=redshift_lens, mass=mass))
    model = af.Collection(galaxies=af.Collection(**galaxy_models), scaling_galaxies=af.Collection(scaling))
    return dataset_list, model


def tracer_from_instance(instance):
    return al.Tracer(galaxies=list(instance.galaxies) + list(instance.scaling_galaxies))
