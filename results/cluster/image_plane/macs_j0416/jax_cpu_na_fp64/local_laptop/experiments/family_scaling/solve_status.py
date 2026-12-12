"""MACS J0416: the certified (fallback settings) solve of each family at the published model (#555).

Run from the profiling checkout root with the CPU environment active::

    python <this folder>/solve_status.py solve_status.json 480

Eager NumPy only, no JIT. Family by family in ``obs_arcs.cat`` order, until the time budget
(seconds) is spent: the family's eager image-plane log L (``FitPositionsImagePairRepeatSolved``),
its analytically solved source centre, and the solve status of the fallback solver and of its own
``fallback()`` (``cluster_standard.certified_solve_status``). The JSON is rewritten after every
family, so a stopped run keeps what it finished.
"""

import json
import sys
import time
from pathlib import Path

root = Path.cwd()
sys.path[:0] = [str(root), str(root / "scripts/misc")]
import autolens as al  # noqa: E402
import numpy as np  # noqa: E402
from likelihood_breakdown import cluster_standard as cluster  # noqa: E402

from _profile_cli import device_info_dict, resources_dict  # noqa: E402

output, budget_s = Path(sys.argv[1]), float(sys.argv[2])
start = time.perf_counter()
cell = cluster.load_cell(root, "macs_j0416")
settings = cluster.solver_settings(True, "macs_j0416")
solver = cluster.build_solver(settings, point_solver="certified", certified_settings="fallback")
model = cluster.model(cell, solved=True, point_centres=[None] * len(cell["dataset_list"]))
instance = model.instance_from_vector(vector=model.physical_values_from_prior_medians)
tracer = al.Tracer(galaxies=list(instance.galaxies), cosmology=cell["cosmology"])
analyses = cluster.analyses(cell, "image_plane", "solved", solver, use_jax=False)
families = {}
for dataset, analysis in zip(cell["dataset_list"], analyses, strict=True):
    if time.perf_counter() - start > budget_s:
        break
    t0 = time.perf_counter()
    fit = analysis.fit_from(instance=instance)
    centre = [float(v) for v in fit.positions.source_plane_coordinate]
    one = {**cell, "dataset_list": [dataset]}
    status = cluster.certified_solve_status(one, solver, tracer, [centre])[dataset.name]
    log_l = float(analysis.log_likelihood_function(instance=instance))
    families[dataset.name] = {
        "redshift": float(dataset.redshift),
        "eager_log_likelihood": log_l if np.isfinite(log_l) else None,
        "eager_log_likelihood_finite": bool(np.isfinite(log_l)),
        "solved_source_centre": centre,
        **status,
        "seconds": time.perf_counter() - t0,
    }
    print(dataset.name, status["flag"], status["n_images"], status["n_observed"], log_l, flush=True)
    result = {
        "experiment": "macs_j0416 certified solve status per family (autolens_profiling#555)",
        "instrument": "macs_j0416",
        "likelihood": "image_plane",
        "fit_positions_cls": cluster.FIT_CLASS_NAMES["image_plane"]["solved"],
        "solver": cluster.settings_record(settings),
        "certified_settings": "fallback",
        "instance": "prior medians (the published model)",
        "budget_s": budget_s,
        "n_families_checked": len(families),
        "n_families_total": len(cell["dataset_list"]),
        "families": families,
        "gallery_revision": cell["gallery_revision"],
        "resources": resources_dict("jax"),
        "device": device_info_dict(),
    }
    output.write_text(json.dumps(result, indent=2, default=float) + "\n")
print(f"wrote {output} ({len(families)} families)", flush=True)
