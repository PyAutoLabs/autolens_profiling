"""The cluster standard cell and its JAX runtime driver (likelihood-lifecycle 2e, #474).

Every setup of one cluster likelihood evaluates one model: the standard cluster of
``dataset/cluster/simple`` (2 main dPIE + 10 scaling-relation dPIE members + 1 NFW host at
z = 0.5; 2 point sources at z = 1.0 and 2.0, so ray-tracing is multi-plane), parameterised the
way ``scripts/cluster/image_plane/likelihood_breakdown.py`` parameterises its fused rows: tight
Gaussian priors on the truth (main-lens centres, dispersions and cut radii free, one shared scaling-relation normalisation,
a free NFW centre), evaluated at the prior-median instance. This module holds that model, the
PointSolver settings of the standard cell, and the runtime driver the two runtime scripts call,
so the runtime and breakdown of one likelihood cannot drift:

- ``scripts/cluster/image_plane/likelihood_runtime.py`` -- the image-plane chi-squared, which
  forward-solves the lens equation with the ``PointSolver`` for every source;
- ``scripts/cluster/source_plane/likelihood_runtime.py`` -- the source-plane chi-squared, which
  ray-traces the observed images back (no solver).

The PointSolver of the standard cell (``--standard-size``, decision D1 on the campaign page) is
the workspace cluster solver the ``cluster-pointsolver-speed`` epic decided to keep (human
2026-10-23): 100 x 100 @ 1.0", ``pixel_scale_precision`` 0.001, ``magnification_threshold`` 0.1,
``residual_threshold`` 10 (on; 10 x precision, PyAutoLens#800, in 2026.10.25.1). Every setting is
passed explicitly so a later library default cannot move the cell. Without ``--standard-size``
the breakdown keeps its historic 200 x 200 @ 0.7", precision 0.01 solver.

The headline of each runtime row is the solved fit class (``FitPositionsImagePairRepeatSolved`` /
``FitPositionsSourceSolved`` with ``PointSolved``: the source centre is solved analytically, so no
free centre is sampled), the class the workspace cluster search uses (decision D3, decided by the
human 2026-10-29: "the cluster default setup should use solved"). It is summed over the two
systems the way a ``FactorGraphModel`` sums its factors and JIT-compiled end to end from a model
instance whose free parameters are arguments. The plain class (``FitPositionsImagePairRepeat`` /
``FitPositionsSource``, free ``Point`` centres) is a sub-row. Every row records ``resources``,
writes ``parity.json`` for the headline class (the JIT value against the eager NumPy
``AnalysisPoint`` in the same process, tolerance 1e-4 x |reference| in fp64) and renders
``fit.png`` from the headline class's eager fits. The two breakdowns decompose the same headline
class.

``--point-solver certified`` (autolens_profiling#545) swaps the image-plane ``PointSolver`` for
``al.CertifiedPointSolver`` (PyAutoLens#910) on the same field (the solver grid's extent), in
the runtime and the breakdown alike; the row is the cell's ``certified`` model variant. The
cluster has one lens plane (every lens at z = 0.5) and two source planes, which the certified
solver supports; the source-plane likelihood solves nothing, so the flag does not apply to it.

``--instrument pandora`` (autolens_profiling#549) runs the same two likelihoods on Pandora
(Abell 2744), the intermediate tier: the 24 observed positions in seven families (z = 1.688 to
5.662) and the gallery's fixed starting model (dPIE pair + NFW host of ``mass.csv`` and all 188
luminosity-scaled members, sigma_ref 150 km/s), pinned in ``pandora_cluster/``. The model has the
same shape as Simple's (tight Gaussians on the reference values, one shared member normalisation,
a free host centre), so its prior-median instance is the gallery model. The image-plane solver
field covers Pandora's +-60" (:data:`PANDORA_SOLVER`). Simple stays the default; its rows are
unchanged. Every row also records the per-family log L (eager NumPy, summing to the headline)
and the absolute JAX-NumPy difference; certified image-plane rows record each family's solve
status, and a row with any flagged solve is labelled diagnostic only.

``--certified-settings fallback`` (autolens_profiling#551) runs the image-plane runtime with the
default certified solver's ``fallback()`` as the primary solver (stop scale / 4, slot rule
``R7B``, repair off; the same field, scale and threshold), so a family the default solve flags can
complete inside JIT, where no fallback runs. The row is the ``certified_fallback`` model variant;
the default certified rows are unchanged. The breakdown and the source-plane likelihood refuse it.

``--instrument macs_j0416`` (autolens_profiling#555) runs both likelihoods on MACS J0416, the
complex tier: Bergamini et al. (2022)'s published model (222 dPIE potentials, H0 = 70) and its 88
families of 237 images at 57 source redshifts (58 planes), downloaded and checksummed into a
gitignored cache by ``macs_j0416_cluster/``. The four largest dispersions are free (tight
Gaussians), so the prior-median instance is the published model; every factor and tracer uses
the model's H0 = 70, Om0 = 0.3 cosmology. ``--cluster-families N`` fits the first N families
(the family-scaling pilot). The image-plane solver field is :data:`MACS_SOLVER`, off-centre to
cover the gallery field; the image-plane steady median times :data:`HEADLINE_N_TIMED_OVERRIDES`
calls.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

#: The two cluster likelihoods (``scripts/cluster/<likelihood>/``).
LIKELIHOODS = ("image_plane", "source_plane")
#: The instrument folder every cluster row is keyed by (``catalogue_lifecycle.DEFAULT_INSTRUMENTS``).
INSTRUMENT = "simple"
#: The cluster datasets a row can be keyed by (``--instrument``; Simple is the default).
DATASETS = ("simple", "pandora", "macs_j0416")

#: The standard cell's PointSolver (decision D1): the workspace cluster solver
#: (``autolens_workspace/scripts/cluster/modeling.py``), kept by the human 2026-10-23 with
#: ``residual_threshold`` on. Explicit, never re-tuned here.
STANDARD_SOLVER = {
    "shape_native": (100, 100),
    "pixel_scales": 1.0,
    "pixel_scale_precision": 0.001,
    "magnification_threshold": 0.1,
    "residual_threshold": 10.0,
}
#: The historic breakdown solver (the tutorial-scale configuration the committed rows used;
#: ``residual_threshold`` was never passed, so the library default applies).
HISTORIC_SOLVER = {
    "shape_native": (200, 200),
    "pixel_scales": 0.7,
    "pixel_scale_precision": 0.01,
    "magnification_threshold": 0.1,
    "residual_threshold": None,
}

#: Pandora's solver field: 120 x 120 @ 1.0" (+-60", ``point_solver/cases.PANDORA_FIELD``), so
#: every observed image (|y| <= 51.9", |x| <= 39.0") lies inside it; the refinement settings
#: are the standard cell's.
PANDORA_SOLVER = {**STANDARD_SOLVER, "shape_native": (120, 120)}
#: MACS J0416's solver field: 136 x 136 @ 1.0" centred on (y, x) = (-19.5", 5.5"), the centre
#: of the gallery field (``macs_j0416_cluster.FIELD``: x -52..63", y -77..38"), so the box spans
#: y -87.5..48.5", x -62.5..73.5", the field plus a 10.5" margin on every side; the refinement
#: settings are the standard cell's.
MACS_SOLVER = {**STANDARD_SOLVER, "shape_native": (136, 136), "origin": (-19.5, 5.5)}

#: The cell whose canonical point solver (``point_solvers.canonical``) the image-plane runtime runs.
POINT_CELL = "cluster/image_plane"

#: The fit classes per likelihood: the solved headline and the plain sub-row (decision D3).
FIT_CLASS_NAMES = {
    "image_plane": {
        "plain": "FitPositionsImagePairRepeat",
        "solved": "FitPositionsImagePairRepeatSolved",
    },
    "source_plane": {"plain": "FitPositionsSource", "solved": "FitPositionsSourceSolved"},
}
#: The arm the row is headlined by (timed, vmapped, witnessed, drawn) and its sub-row (D3, human
#: 2026-10-29). The workspace cluster search fits ``FitPositionsSourceSolved``.
HEADLINE_ARM = "solved"
SUB_ARM = "plain"
#: Steady repeats of the JIT block: the image-plane call re-runs the multi-plane forward solve.
N_REPEATS = {"image_plane": 3, "source_plane": 10}
#: Individually timed calls of the headline steady median (after 5 warm calls), fixed so a slow
#: cell (Pandora's image plane, ~0.3 s per call) still times 200 rather than the budget's share.
HEADLINE_N_TIMED = 200
#: Per (dataset, likelihood), a smaller timed count where 200 calls would take over half an hour
#: (MACS J0416's image plane re-solves 88 families per call).
HEADLINE_N_TIMED_OVERRIDES = {("macs_j0416", "image_plane"): 20}
#: The vmap batch per backend: the A100 table has no cluster entry, and on CPU the batch is
#: capped at 3 like every other cell (``vram.config._NON_GPU_BATCH_CAP``).
VMAP_BATCH = {"cpu": 3, "gpu": 16}
#: The parity quantity both runtime rows compare.
PARITY_QUANTITY = (
    "log_likelihood_function summed over both systems (JIT AnalysisPoint, the headline solved fit "
    "class) at the prior-median instance, vs the eager NumPy AnalysisPoint in the same process"
)


def solver_settings(standard: bool, dataset: str = INSTRUMENT) -> dict:
    """The PointSolver settings of the standard cell (``standard``) or the historic breakdown;
    Pandora and MACS J0416 have one field each (:data:`PANDORA_SOLVER`, :data:`MACS_SOLVER`)
    either way."""
    if dataset == "pandora":
        return dict(PANDORA_SOLVER)
    if dataset == "macs_j0416":
        return dict(MACS_SOLVER)
    return dict(STANDARD_SOLVER if standard else HISTORIC_SOLVER)


def dataset_of(cli) -> str:
    """The cluster dataset a CLI names (``--instrument``; Simple when omitted)."""
    dataset = getattr(cli, "instrument", None) or INSTRUMENT
    if dataset not in DATASETS:
        raise SystemExit(f"cluster cells are keyed by instrument {DATASETS}, not {dataset!r}")
    return dataset


def headline_n_timed(dataset: str, likelihood: str) -> int:
    """The individually timed calls of the headline steady median (:data:`HEADLINE_N_TIMED`)."""
    return HEADLINE_N_TIMED_OVERRIDES.get((dataset, likelihood), HEADLINE_N_TIMED)


def cluster_families_of(cli, dataset: str) -> int | None:
    """``--cluster-families`` (MACS J0416 only; None = every family)."""
    n = getattr(cli, "cluster_families", None)
    if n is not None and dataset != "macs_j0416":
        raise SystemExit(
            f"--cluster-families applies to --instrument macs_j0416 only, not {dataset!r} "
            "(autolens_profiling#555; no row written)"
        )
    return n


def settings_record(settings: dict) -> dict:
    """The JSON form of :func:`solver_settings` (tuples as lists, the default spelled out)."""
    record = {
        "grid_shape_native": list(settings["shape_native"]),
        "grid_pixel_scales": settings["pixel_scales"],
        "pixel_scale_precision": settings["pixel_scale_precision"],
        "magnification_threshold": settings["magnification_threshold"],
        "residual_threshold": settings["residual_threshold"],
        "residual_threshold_source": (
            "explicit" if settings["residual_threshold"] is not None else "library default"
        ),
    }
    if settings.get("origin") is not None:
        record["grid_origin"] = list(settings["origin"])
    return record


def build_solver(
    settings: dict,
    *,
    use_jax: bool = True,
    point_solver: str = "triangle",
    certified_settings: str = "default",
):
    """``al.PointSolver.for_grid`` with every setting of ``settings`` passed explicitly, or, for
    ``point_solver="certified"``, ``al.CertifiedPointSolver.for_grid`` on the same grid (field
    box = the grid's extent, the same ``magnification_threshold``, library defaults otherwise;
    ``likelihood_breakdown/point_solvers.py``), or its ``fallback()`` for
    ``certified_settings="fallback"`` (#551)."""
    import autolens as al

    from . import point_solvers

    grid = al.Grid2D.uniform(
        shape_native=tuple(settings["shape_native"]),
        pixel_scales=settings["pixel_scales"],
        origin=tuple(settings.get("origin") or (0.0, 0.0)),
    )
    kwargs = {
        "pixel_scale_precision": settings["pixel_scale_precision"],
        "magnification_threshold": settings["magnification_threshold"],
        "use_jax": use_jax,
    }
    if settings["residual_threshold"] is not None:
        kwargs["residual_threshold"] = settings["residual_threshold"]
    return point_solvers.build(
        point_solver,
        grid,
        triangle_kwargs=kwargs,
        magnification_threshold=settings["magnification_threshold"],
        certified_settings=certified_settings,
    )


def refuse_certified_if_needed(cli, solver, cell: dict) -> None:
    """``point_solvers.refuse_if_needed`` for the cluster cell: every source plane checked."""
    from . import point_solvers

    point_solvers.refuse_if_needed(
        cli,
        solver,
        cell["tracer"],
        plane_redshifts=tuple(float(d.redshift) for d in cell["dataset_list"]),
        certified_settings_supported=True,
    )


# --------------------------------------------------------------------------- the cell


def load_cell(
    profiling_root: Path, dataset: str = INSTRUMENT, *, n_families: int | None = None
) -> dict:
    """The dataset, scaling table and truth tracer of the standard cluster (or Pandora, or MACS
    J0416 with its first ``n_families`` families)."""
    if dataset == "pandora":
        return load_pandora()
    if dataset == "macs_j0416":
        return load_macs_j0416(n_families=n_families)
    import autolens as al
    import numpy as np

    from _profile_cli import auto_simulate_if_missing
    from simple_cluster import GALLERY_REVISION, cosmology

    dataset_path = Path(profiling_root) / "dataset" / "cluster" / INSTRUMENT
    auto_simulate_if_missing(
        dataset_path, dataset_type="cluster", instrument=INSTRUMENT, workspace_root=profiling_root
    )
    dataset_list = al.list_from_csv(file_path=dataset_path / "point_datasets.csv")
    truth = al.from_json(file_path=dataset_path / "tracer.json")
    lens_plane, *source_planes = truth.planes
    # Only mass and point profiles enter the timed likelihood.
    lenses = [al.Galaxy(redshift=g.redshift, mass=g.mass) for g in lens_plane[:-1]]
    host = lens_plane[-1]
    lenses.append(al.Galaxy(redshift=host.redshift, dark=host.dark))
    centres = [plane[0].bulge.centre for plane in source_planes]
    sources = [
        al.Galaxy(redshift=d.redshift, **{d.name: al.ps.Point(centre=c)})
        for d, c in zip(dataset_list, centres, strict=True)
    ]
    return {
        "dataset": INSTRUMENT,
        "dataset_list": dataset_list,
        "gallery_revision": GALLERY_REVISION,
        "lenses": lenses,
        "source_centres": centres,
        "cosmology": cosmology(),
        "tracer": al.Tracer(galaxies=lenses + sources, cosmology=cosmology()),
        "positions_list": [np.asarray(d.positions) for d in dataset_list],
        "n_mass_profiles": len(lenses),
    }


def load_pandora(directory: Path | None = None) -> dict:
    """Pandora's families and the gallery reference tracer, from the pinned ``pandora_cluster/``
    inputs (checked by ``_profile_cli.validate_pandora_cluster``). The tracer holds the dPIE pair,
    the NFW host, the 188 members at sigma_ref 150 km/s and one ``PointSolved`` per family."""
    import autolens as al
    import numpy as np

    import pandora_cluster
    from _profile_cli import validate_pandora_cluster

    directory = Path(directory) if directory is not None else pandora_cluster.DIRECTORY
    loaded = validate_pandora_cluster(directory)
    dataset_list = loaded["dataset_list"]
    source_redshift = max(float(d.redshift) for d in dataset_list)
    main = loaded["main"]
    lenses = main + pandora_cluster.member_galaxies(loaded["members"], source_redshift)
    sources = [
        al.Galaxy(redshift=d.redshift, **{d.name: al.ps.PointSolved()}) for d in dataset_list
    ]
    return {
        "dataset": "pandora",
        "dataset_list": dataset_list,
        "gallery_revision": pandora_cluster.GALLERY_REVISION,
        "main": main,
        "members": loaded["members"],
        "source_redshift": source_redshift,
        "lenses": lenses,
        "source_centres": None,
        "cosmology": pandora_cluster.cosmology(),
        "tracer": al.Tracer(galaxies=lenses + sources, cosmology=pandora_cluster.cosmology()),
        "positions_list": [np.asarray(d.positions) for d in dataset_list],
        "n_mass_profiles": len(lenses),
        "inputs": {
            name: {"sha256": pandora_cluster.SHA256[name]} for name in pandora_cluster.INPUTS
        },
    }


def load_macs_j0416(cache: Path | None = None, *, n_families: int | None = None) -> dict:
    """MACS J0416's first ``n_families`` families (all 88 when None) and the published tracer,
    from the checksummed catalogue (``_profile_cli.validate_macs_j0416_cluster``). The tracer
    holds the 222 dPIE potentials, normalised to the highest redshift of all 88 families, and one
    ``PointSolved`` per fitted family, with the model's H0 = 70 cosmology."""
    import autolens as al
    import numpy as np

    import macs_j0416_cluster
    from _profile_cli import validate_macs_j0416_cluster

    loaded = validate_macs_j0416_cluster(cache, n_families)
    dataset_list = loaded["dataset_list"]
    zmax = loaded["source_redshift"]
    lenses = macs_j0416_cluster.lens_galaxies(loaded["components"], zmax)
    sources = [
        al.Galaxy(redshift=d.redshift, **{d.name: al.ps.PointSolved()}) for d in dataset_list
    ]
    # Multi-plane tracing scales each deflection relative to the last plane, so a subset whose
    # highest family sits below zmax keeps an empty plane at zmax (the profiles' normalisation).
    anchor = max(float(d.redshift) for d in dataset_list) < zmax
    if anchor:
        sources.append(al.Galaxy(redshift=zmax))
    cosmology = macs_j0416_cluster.cosmology()
    return {
        "dataset": "macs_j0416",
        "dataset_list": dataset_list,
        "gallery_revision": macs_j0416_cluster.GALLERY_REVISION,
        "components": loaded["components"],
        "source_redshift": zmax,
        "lenses": lenses,
        "source_centres": None,
        "cosmology": cosmology,
        "tracer": al.Tracer(galaxies=lenses + sources, cosmology=cosmology),
        "positions_list": [np.asarray(d.positions) for d in dataset_list],
        "n_mass_profiles": len(lenses),
        "n_families": len(dataset_list),
        "normalisation_plane": anchor,
        "inputs": {
            name: {
                "sha256": macs_j0416_cluster.SHA256[name],
                "url": macs_j0416_cluster.BASE_URL + name,
            }
            for name in macs_j0416_cluster.INPUTS
        },
    }


def backtraced_centres(cell: dict) -> list[tuple[float, float]]:
    """Per system, the centroid of its observed images traced to its source plane (the image-
    plane breakdown's step 1: what a fit derives from its ``Point`` centre)."""
    import autolens as al
    import numpy as np

    tracer = cell["tracer"]
    centres = []
    for d, positions in zip(cell["dataset_list"], cell["positions_list"]):
        index = tracer.plane_index_via_redshift_from(redshift=float(d.redshift))
        traced = np.asarray(
            tracer.traced_grid_2d_list_from(grid=al.Grid2DIrregular(positions))[index]
        )
        centres.append(tuple(float(v) for v in traced.mean(axis=0)))
    return centres


def model(cell: dict, *, solved: bool, point_centres):
    """Build the shared gallery lens model and attach the fitted point profiles."""
    import autofit as af
    import autolens as al

    from simple_cluster import gaussian, lens_model

    if cell.get("dataset") == "pandora":
        import pandora_cluster

        model = pandora_cluster.lens_model(cell["main"], cell["members"], cell["source_redshift"])
    elif cell.get("dataset") == "macs_j0416":
        import macs_j0416_cluster

        model = macs_j0416_cluster.lens_model(cell["components"], cell["source_redshift"])
        if cell["normalisation_plane"]:
            model.galaxies["normalisation_plane"] = af.Model(
                al.Galaxy, redshift=cell["source_redshift"]
            )
    else:
        model = lens_model(cell["lenses"])
    for i, (d, centre) in enumerate(zip(cell["dataset_list"], point_centres)):
        if solved:
            point = af.Model(al.ps.PointSolved)
        else:
            point = af.Model(al.ps.Point)
            point.centre.centre_0 = gaussian(centre[0])
            point.centre.centre_1 = gaussian(centre[1])
        model.galaxies[f"source_{i}"] = af.Model(
            al.Galaxy, redshift=float(d.redshift), **{d.name: point}
        )

    return model


def fit_classes(likelihood: str) -> dict:
    import autolens as al

    return {arm: getattr(al, name) for arm, name in FIT_CLASS_NAMES[likelihood].items()}


#: How the timed JAX likelihood builds its factors (cluster usability 3.10): ``shared`` through
#: ``AnalysisPoint.list_from`` (PyAutoLens#922), which traces the lens model once for every family,
#: as the workspace cluster scripts do. The eager NumPy reference is always built per family:
#: ``list_from`` falls back to per-family fitting on NumPy anyway.
FAMILY_TRACING = "shared"


def analyses(
    cell: dict, likelihood: str, arm: str, solver, *, use_jax: bool, shared: bool = False
) -> list:
    """One ``AnalysisPoint`` per system (the factors a cluster fit sums); with ``shared``, built by
    ``AnalysisPoint.list_from`` so they share one trace of the lens model."""
    import autolens as al

    cls = fit_classes(likelihood)[arm]
    kwargs = {"cosmology": cell.get("cosmology"), "use_jax": use_jax}
    if shared:
        return al.AnalysisPoint.list_from(
            dataset_list=cell["dataset_list"], solver=solver, fit_positions_cls=cls, **kwargs
        )
    return [
        al.AnalysisPoint(dataset=d, solver=solver, fit_positions_cls=cls, **kwargs)
        for d in cell["dataset_list"]
    ]


# --------------------------------------------------------------------------- the runtime


def certified_solve_status(cell: dict, solver, tracer, solved_centres) -> dict:
    """Per family, the certified solve of ``tracer`` (the timed instance) at its analytically
    solved source centre (beta*): the flag and its causes, the number of images and how many are
    certified (eager, concrete). A flagged solve also records its ``fallback()`` re-solve, which
    the eager fit runs and the traced (JIT) fit cannot."""
    import numpy as np

    def one(s, d, centre):
        result = s.solve_result(
            tracer=tracer, source_plane_coordinate=tuple(centre), plane_redshift=float(d.redshift)
        )
        mask = np.asarray(result.image_mask)
        return {
            "flag": bool(result.flag),
            "causes": list(result.causes()),
            "n_images": int(mask.sum()),
            "n_certified": int((np.asarray(result.certified) & mask).sum()),
        }

    status = {}
    for d, centre in zip(cell["dataset_list"], solved_centres, strict=True):
        entry = {**one(solver, d, centre), "n_observed": len(d.positions)}
        if entry["flag"]:
            entry["fallback"] = one(solver.fallback(), d, centre)
        status[d.name] = entry
    return status


def summed_likelihood(model, analysis_list):
    """Rebuild the physical model from its free parameters inside the timed JIT and sum the
    factors as ``FactorGraphModel.log_likelihood_function`` does: the first analysis whose
    ``shared_state_from`` returns state (the lead factor) computes it once, and every factor
    receives it. ``full.shared_state_used`` records, at trace time, whether one did."""
    import jax.numpy as jnp

    def full(params):
        instance = model.instance_from_vector(vector=params, xp=jnp)
        shared = None
        for a in analysis_list:
            shared = a.shared_state_from(instance)
            if shared is not None:
                break
        full.shared_state_used = shared is not None
        if shared is None:
            return sum(a.log_likelihood_function(instance=instance) for a in analysis_list)
        return sum(
            a.log_likelihood_function(instance=instance, shared=shared) for a in analysis_list
        )

    full.shared_state_used = None
    return full


def run_runtime(likelihood: str, cli, *, profiling_root: Path) -> Path:
    """The JAX runtime row of a cluster likelihood: eager NumPy reference, JIT full pipeline
    (lower / compile / first call / steady), the steady median and the vmap per call of the
    headline (solved) class, the plain sub-row, ``resources``, ``parity.json`` and ``fit.png``.
    Returns the row's path."""
    if likelihood not in LIKELIHOODS:
        raise ValueError(f"unknown cluster likelihood {likelihood!r}; expected {LIKELIHOODS}")
    import time

    import autolens as al
    import jax
    import jax.numpy as jnp
    import numpy as np
    from autofit.jax import register_model
    from gradient import harness as gradient_harness
    from hazards import property_cell

    from _profile_cli import (
        device_info_dict,
        render_fit_png,
        resolve_output_paths,
        resources_dict,
        write_parity_json,
    )

    from . import point_solvers, timing
    from .provenance import thread_environment

    dataset = dataset_of(cli)

    timer = timing.Timer()
    jit_records: dict[str, dict] = {}
    n_repeats = N_REPEATS[likelihood]

    with timer.section("cell_load"):
        cell = load_cell(profiling_root, dataset, n_families=cluster_families_of(cli, dataset))
    standard = bool(cli.standard_size)
    if likelihood == "image_plane":
        # The cell's canonical solver unless --point-solver names one: certified since
        # 2026-12-06 (catalogue/solver_changes.json; the triangle solver loses an image).
        cli = point_solvers.resolve(cli, POINT_CELL)
    point_solver = point_solvers.solver_kind(cli)
    certified_settings = point_solvers.certified_settings(cli)
    # Non-default certified settings (#551): the image-plane runtime only, certified only.
    point_solvers.refuse_settings_if_unsupported(cli, supported=likelihood == "image_plane")
    if (
        likelihood == "image_plane"
        and gradient_harness.gradient_requested()
        and certified_settings != "default"
    ):
        raise SystemExit(
            f"--certified-settings {certified_settings}: a gradient row is the certified "
            "solver's default settings only (autolens_profiling#551; no row written)"
        )
    if likelihood == "image_plane":
        point_solvers.refuse_if_needed(cli, certified_settings_supported=True)
        settings = solver_settings(standard, dataset)
        with timer.section("solver_build"):
            solver = build_solver(
                settings, point_solver=point_solver, certified_settings=certified_settings
            )
        refuse_certified_if_needed(cli, solver, cell)
        point_centres = backtraced_centres(cell)
        point_centres_source = (
            "plain sub-row only: back-traced centroid of each system's observed images"
        )
    else:
        if point_solver != "triangle":
            raise SystemExit(
                "--point-solver certified: the source-plane likelihood solves nothing "
                "(autolens_profiling#545; no row written)"
            )
        settings, solver = None, None
        if cell["source_centres"] is None:
            # Pandora is observed data: no true source centres exist.
            point_centres = backtraced_centres(cell)
            point_centres_source = (
                "plain sub-row only: back-traced centroid of each system's observed images"
            )
        else:
            point_centres = cell["source_centres"]
            point_centres_source = "plain sub-row only: the simulator's true source centres"

    arms: dict[str, Any] = {}
    headline_compiled = None
    eager_fits = None
    solved_centres = None
    # The headline first: its compiled pipeline is kept for the steady median.
    for arm in (HEADLINE_ARM, SUB_ARM):
        print(f"\n--- {likelihood} {arm}: {FIT_CLASS_NAMES[likelihood][arm]} ---")
        m = model(cell, solved=arm == "solved", point_centres=point_centres)
        instance = m.instance_from_vector(vector=m.physical_values_from_prior_medians)
        register_model(m)
        params = jnp.asarray(m.physical_values_from_prior_medians)

        eager = analyses(cell, likelihood, arm, solver, use_jax=False)
        if point_solver == "certified":
            # The certified eager path runs a jitted JAX solve: compile it before the timed call.
            for a in eager:
                a.log_likelihood_function(instance=instance)
        t0 = time.perf_counter()
        eager_value = float(sum(a.log_likelihood_function(instance=instance) for a in eager))
        eager_s = time.perf_counter() - t0
        print(f"  eager NumPy log L = {eager_value!r} ({eager_s:.3f} s)")
        if arm == HEADLINE_ARM:
            # The per-family breakdown of the headline: each factor's eager NumPy log L.
            per_family = {
                d.name: float(a.log_likelihood_function(instance=instance))
                for d, a in zip(cell["dataset_list"], eager, strict=True)
            }
            eager_fits = [a.fit_from(instance=instance) for a in eager]
            headline_tracer = al.Tracer(
                galaxies=list(instance.galaxies), cosmology=cell.get("cosmology")
            )
            # The analytically solved source centre (beta*) of each system, as the fit read it.
            solved_centres = [
                [float(v) for v in fit.positions.source_plane_coordinate] for fit in eager_fits
            ]

        full = summed_likelihood(
            m,
            analyses(
                cell, likelihood, arm, solver, use_jax=True, shared=FAMILY_TRACING == "shared"
            ),
        )
        if arm == HEADLINE_ARM and gradient_harness.gradient_requested():
            # Phase 6 (#507): the headline (solved) class's own fused likelihood.
            device = "gpu" if jax.default_backend() == "gpu" else "cpu"
            return gradient_harness.run_gradient(
                full,
                params,
                point=gradient_harness.POINT_PRIOR_MEDIANS,
                dataset_type="cluster",
                variant=likelihood,
                instrument=dataset,
                setup_id=f"jax_{device}_na_fp64",
                path=getattr(cli, "output_path", None),
                configuration={
                    "arm": arm,
                    "fit_positions_cls": FIT_CLASS_NAMES[likelihood][arm],
                    **(
                        {"point_solver": point_solvers.record(point_solver, solver, settings)}
                        if solver is not None
                        else {}
                    ),
                },
                # The non-canonical solver's row is its own variant folder (#545).
                model_variant=point_solvers.model_variant(point_solver, POINT_CELL)
                if likelihood == "image_plane"
                else None,
            )
        if arm == HEADLINE_ARM and property_cell.properties_requested():
            # The six likelihood checks (scripts/misc/hazards) of the headline class.
            truth = property_cell.at_truth()
            return property_cell.run_properties(
                m,
                property_cell.SummedAnalysis(
                    analyses(
                        cell,
                        likelihood,
                        arm,
                        solver,
                        use_jax=True,
                        shared=FAMILY_TRACING == "shared",
                    )
                ),
                list(m.physical_values_from_prior_medians)
                if truth
                else property_cell.central_draw(m),
                point="prior_medians" if truth else "central_draw",
                point_description="The medians of the priors, which are the simulated truth"
                if truth
                else "A draw from the central 20% of every prior (seed 235)",
                dataset_type="cluster",
                variant=likelihood,
                instrument=dataset,
                setup_id=f"jax_{'gpu' if jax.default_backend() == 'gpu' else 'cpu'}_na_fp64",
                path=getattr(cli, "output_path", None),
                configuration={
                    "arm": arm,
                    "fit_positions_cls": FIT_CLASS_NAMES[likelihood][arm],
                    "point_solver": point_solver if solver is not None else None,
                },
            )
        compiled, result = timing.jit_profile(
            full,
            f"full_pipeline_{arm}",
            params,
            n_repeats=n_repeats,
            timer=timer,
            jit_records=jit_records,
        )
        jit_value = float(result)
        print(f"  JIT log L = {jit_value!r}")
        arms[arm] = {
            "fit_positions_cls": FIT_CLASS_NAMES[likelihood][arm],
            "free_parameters": int(m.prior_count),
            "eager_log_likelihood": eager_value,
            "eager_single_call_s": eager_s,
            "log_likelihood_jit": jit_value,
            "single_jit_block_s": jit_records[f"full_pipeline_{arm}"]["steady_per_call_s"],
            "jit_phases": jit_records[f"full_pipeline_{arm}"],
            "shared_state_used": full.shared_state_used,
        }
        if arm == HEADLINE_ARM:
            headline_compiled, headline_params, full_headline = compiled, params, full
        else:
            del compiled
        gc.collect()

    headline_cls = FIT_CLASS_NAMES[likelihood][HEADLINE_ARM]
    full_per_call = arms[HEADLINE_ARM]["single_jit_block_s"]
    full_median = timing.headline_steady_median(
        headline_compiled,
        headline_params,
        block_mean_s=full_per_call,
        n_timed=headline_n_timed(dataset, likelihood),
    )
    del headline_compiled
    jax.clear_caches()
    gc.collect()

    # vmap: the batched cost a sampler pays per point (the catalogue's JAX per-call headline).
    backend = jax.default_backend()
    batch_size = VMAP_BATCH["gpu" if backend == "gpu" else "cpu"]
    print(f"\n--- vmap {headline_cls} (batch {batch_size}, cluster_standard.VMAP_BATCH) ---")
    vmap: dict[str, Any] | None = None
    attempts = []
    for nb in sorted({batch_size, max(1, batch_size // 2), 1}, reverse=True):
        batched = jax.tree_util.tree_map(
            lambda leaf, n=nb: jnp.broadcast_to(leaf, (n, *jnp.shape(leaf))), headline_params
        )
        try:
            per_call = timing.vmap_profile(
                full_headline,
                "full_pipeline",
                batched,
                nb,
                n_repeats=n_repeats,
                timer=timer,
                jit_records=jit_records,
            )
        except Exception as exc:  # noqa: BLE001 — a failed vmap must not cost the row
            attempts.append(
                {"batch": nb, "status": type(exc).__name__, "error": str(exc).splitlines()[0][:300]}
            )
            print(f"  vmap batch {nb}: {type(exc).__name__}, trying smaller")
            jax.clear_caches()
            gc.collect()
            continue
        vmap = {
            "batch_size": nb,
            "batch_size_resolved": batch_size,
            "batch_size_source": "declared (cluster_standard.VMAP_BATCH)",
            "batch_time": per_call * nb,
            "per_call": per_call,
            "speedup_vs_single_jit": round(full_per_call / per_call, 2),
            "instances": "the prior-median instance broadcast to the batch",
            "attempts": attempts,
        }
        break
    jax.clear_caches()
    gc.collect()

    al_version = al.__version__
    if dataset == "pandora":
        import pandora_cluster

        instance_text = (
            "prior medians of tight Gaussians on the gallery's fixed starting model "
            f"(autolens_visualization {pandora_cluster.GALLERY_SCRIPT}: mass.csv dPIE pair + NFW "
            f"host, {len(cell['members'].luminosities)} members at sigma_ref "
            f"{pandora_cluster.SIGMA_REF:g} km/s; cluster_standard.model)"
        )
    elif dataset == "macs_j0416":
        import macs_j0416_cluster

        instance_text = (
            "prior medians of tight Gaussians on the published Bergamini et al. (2022) model "
            f"(best.par, ported from autolens_visualization {macs_j0416_cluster.GALLERY_SCRIPT}: "
            f"{macs_j0416_cluster.N_LENSES} dPIE potentials, the {macs_j0416_cluster.N_FREE_SIGMA} "
            "largest dispersions free; cluster_standard.model)"
        )
    else:
        instance_text = "prior medians of tight Gaussians on the truth (cluster_standard.model)"
    configuration = {
        "gallery_revision": cell["gallery_revision"],
        "n_images_per_family": {d.name: len(d.positions) for d in cell["dataset_list"]},
        "mass_parameterization": (
            "dPIEMass (elliptical; sigma, r_core, r_cut)"
            if dataset == "macs_j0416"
            else "dPIEMassSph (sigma, r_core, r_cut)"
        ),
        "likelihood": f"{likelihood} ({headline_cls})",
        "headline_arm": HEADLINE_ARM,
        "sub_row_arm": SUB_ARM,
        "n_systems": len(cell["dataset_list"]),
        "n_images_total": int(sum(len(p) for p in cell["positions_list"])),
        "n_planes": len(cell["tracer"].planes),
        "n_mass_profiles": cell["n_mass_profiles"],
        "free_parameters": arms[HEADLINE_ARM]["free_parameters"],
        "solved_source_centres": solved_centres,
        "solved_source_centres_source": (
            "the headline fit's analytic beta* (source_plane_coordinate) per system, eager"
        ),
        "point_centres": [list(c) for c in point_centres],
        "point_centres_source": point_centres_source,
        "instance": instance_text,
        # The settings of the solver that ran (#545: certified rows once carried the triangle's).
        "solver": (
            point_solvers.settings(
                point_solver,
                solver,
                settings_record(settings),
                certified_settings=certified_settings,
            )
            if settings is not None
            else None
        ),
        "point_solver": (
            point_solvers.record(
                point_solver,
                solver,
                settings_record(settings),
                cell=POINT_CELL,
                certified_settings=certified_settings,
            )
            if settings is not None
            else None
        ),
        "eager_warmed_before_timing": point_solver == "certified",
        "standard_size": bool(cli.standard_size),
        "n_repeats": n_repeats,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
    }
    if dataset == "pandora":
        configuration["dataset"] = (
            "pandora (Abell 2744), autolens_visualization dataset/cluster/a2744"
        )
        configuration["inputs"] = cell["inputs"]
        configuration["n_scaling_members"] = len(cell["members"].luminosities)
        configuration["sigma_ref_km_s"] = pandora_cluster.SIGMA_REF
        configuration["source_redshifts"] = {
            d.name: float(d.redshift) for d in cell["dataset_list"]
        }
    if dataset == "macs_j0416":
        import macs_j0416_cluster

        configuration["dataset"] = (
            "macs_j0416 (MACS J0416.1-2403), Bergamini et al. (2022) best.par + obs_arcs.cat, "
            "downloaded and checksummed (macs_j0416_cluster/)"
        )
        configuration["inputs"] = cell["inputs"]
        configuration["cosmology"] = {"H0": macs_j0416_cluster.H0, "Om0": macs_j0416_cluster.OM0}
        configuration["n_families"] = cell["n_families"]
        configuration["n_families_total"] = macs_j0416_cluster.N_FAMILIES
        configuration["family_subset"] = (
            "every family"
            if cell["n_families"] == macs_j0416_cluster.N_FAMILIES
            else f"the first {cell['n_families']} families in obs_arcs.cat order (--cluster-families)"
        )
        configuration["normalisation_redshift"] = cell["source_redshift"]
        configuration["normalisation_plane"] = (
            "an empty galaxy at the normalisation redshift keeps it the last plane"
            if cell["normalisation_plane"]
            else "the highest fitted family is at the normalisation redshift"
        )
        configuration["free_sigma_potentials"] = macs_j0416_cluster.free_sigma_indices(
            cell["components"]
        )
        configuration["source_redshifts"] = {
            d.name: float(d.redshift) for d in cell["dataset_list"]
        }
        configuration["headline_n_timed"] = headline_n_timed(dataset, likelihood)
    if likelihood == "image_plane":
        configuration["n_predicted_images_per_family"] = {
            d.name: int(np.isfinite(np.asarray(fit.positions.model_data)).all(axis=1).sum())
            for d, fit in zip(cell["dataset_list"], eager_fits, strict=True)
        }
        if point_solver == "certified":
            configuration["certified_solve_status"] = certified_solve_status(
                cell, solver, headline_tracer, solved_centres
            )
            flagged = sorted(
                name
                for name, status in configuration["certified_solve_status"].items()
                if status["flag"]
            )
            configuration["solve_complete"] = not flagged
            if flagged:
                configuration["diagnostic_only"] = (
                    f"the certified solve is flagged for {', '.join(flagged)} at the timed "
                    "instance: these times are diagnostic only"
                )
    summary: dict[str, Any] = {
        "autolens_version": al_version,
        "device": device_info_dict(),
        "resources": resources_dict("jax"),
        "thread_environment": thread_environment(),
        "instrument": dataset,
        "model": likelihood,
        "fit_positions_cls": headline_cls,
        "use_mixed_precision": bool(cli.use_mixed_precision),
        "configuration": configuration,
        "eager_log_likelihood": arms[HEADLINE_ARM]["eager_log_likelihood"],
        "log_likelihood_jit": arms[HEADLINE_ARM]["log_likelihood_jit"],
        "jax_numpy_abs_diff": (
            abs(
                arms[HEADLINE_ARM]["log_likelihood_jit"]
                - arms[HEADLINE_ARM]["eager_log_likelihood"]
            )
            if np.isfinite(arms[HEADLINE_ARM]["log_likelihood_jit"])
            else None
        ),
        "per_family_log_likelihood": {
            "values": per_family,
            "sum": float(sum(per_family.values())),
            "source": "eager NumPy AnalysisPoint per family (the headline class); sums to "
            "eager_log_likelihood",
            # A flagged certified solve makes its family NaN, and the sum with it (the headline
            # stays that full sum, human 2026-12-13); the families that solve, summed alongside.
            "non_finite_families": sorted(k for k, v in per_family.items() if not np.isfinite(v)),
            "finite_sum": float(sum(v for v in per_family.values() if np.isfinite(v))),
            "n_finite_families": sum(1 for v in per_family.values() if np.isfinite(v)),
        },
        "family_tracing": {
            "mode": FAMILY_TRACING,
            "shared_state_used": arms[HEADLINE_ARM]["shared_state_used"],
            "note": "the timed JAX likelihood is built with AnalysisPoint.list_from and summed "
            "through the lead factor's shared_state_from, as FactorGraphModel does; the eager "
            "NumPy reference is built per family",
        },
        "full_pipeline_single_jit": full_per_call,
        **full_median,
        "vmap": vmap
        if vmap is not None
        else {"status": "failed", "attempts": attempts, "note": "every vmap batch failed"},
        "jit_phases": jit_records,
        # Both arms in full; ``headline_arm`` names the one the top-level fields report.
        "headline_arm": HEADLINE_ARM,
        "solved": arms["solved"],
        "plain": arms["plain"],
    }
    dict_path, _chart = resolve_output_paths(
        cli,
        default_dir=profiling_root / "results" / "runtime" / "cluster" / likelihood,
        default_basename=f"{likelihood}_likelihood_summary_{dataset}_v{al_version}",
        cell=likelihood,
        hints=summary,
        canonical_solver=point_solvers.canonical(POINT_CELL)
        if likelihood == "image_plane"
        else None,
        certified_settings=certified_settings if likelihood == "image_plane" else None,
    )
    dict_path.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n  Row written: {dict_path}")
    timer.summary()

    # Parity witness: the JIT value against the eager NumPy AnalysisPoint of the same model,
    # instance and solver in this process, after every timed region (1e-4 x |reference|, fp64).
    write_parity_json(
        dict_path.parent,
        log_likelihood=arms[HEADLINE_ARM]["log_likelihood_jit"],
        reference_log_likelihood=arms[HEADLINE_ARM]["eager_log_likelihood"],
        use_mixed_precision=cli.use_mixed_precision,
        reference_source=(
            f"eager NumPy AnalysisPoint(use_jax=False, {headline_cls}) "
            f"summed over {len(cell['dataset_list'])} systems in the same process: same dataset, "
            f"model, instance and solver ({point_solvers.SOLVER_CLASSES[point_solver]})"
        ),
        autolens_version=al_version,
        quantity=PARITY_QUANTITY,
        dataset_type="cluster",
    )
    # Fit figure (likelihood-lifecycle 1B): every system's eager headline (solved) fit at the
    # headline instance.
    if not np.isfinite(arms[HEADLINE_ARM]["eager_log_likelihood"]):
        print("  WARNING: the eager reference is not finite; fit.png still drawn")
    render_fit_png(eager_fits, dict_path.parent, dataset_type="cluster", cli=cli, solver=solver)
    return dict_path
