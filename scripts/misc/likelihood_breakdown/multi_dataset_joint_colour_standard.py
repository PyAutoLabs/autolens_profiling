"""Shared drivers for the multi-wavelength joint standard-size cell (joint-inversion 8b, #572).

A ``multi_dataset/delaunay_joint_colour/hst_f160w`` cell is one ``al.AnalysisImagingJoint``
likelihood of HST F814W and WFC3/IR F160W (design D12). Each band has its own linear light and its
own source on one Delaunay mesh, and an ``al.reg.ColourDifference`` draws the two sources towards
the same colour, so both are solved as one system.

- Exposure 0, the reference, IS phase 2a's imaging standard cell of ``hst``
  (``_production_config.standard_jax_cell("delaunay", "hst")``).
- F160W has the same production rules applied to its own data (over-sampling and adapt image).
- The lens and MGE priors are shared. Each band has a free ``AdaptSplit`` of its own, and the
  colour regularization a free coefficient and flux scale. These priors come after the imaging
  cell's, so the profiled draw has the imaging cell's draw 0 for every parameter they share.

Run variants, for comparison with the cell of record (one exposure per band, coupled):

- ``--exposures-per-band 2``: exposures of one band share a source, as in ``delaunay_joint``.
- ``--independent-bands``: no colour regularization, so each band is solved on its own.

The breakdown repeats every timing ``--repeats`` times (5), after one call which is not counted.

The runtime drivers are ``multi_dataset_joint_standard.py``'s. :func:`run_breakdown` measures the
joint solve directly, coupled and independent, from the same matrices.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import multi_dataset_joint_standard as mj

VARIANT = "delaunay_joint_colour"
INSTRUMENT = "hst_f160w"
#: The dataset folder and simulator name.
DATASET = "multi_dataset_joint_colour"
#: The terms of the evidence which the joint solve supplies, in the order they are computed.
JOINT_TERMS = (
    "reconstruction",
    "regularization_term",
    "log_det_curvature_reg_matrix_term",
    "log_det_regularization_matrix_term",
)
MATRIX_NAMES = ("curvature_matrix", "data_vector", "regularization_matrix")


def colour_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    parser.add_argument("--exposures-per-band", type=int, choices=(1, 2), default=1)
    parser.add_argument("--independent-bands", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args, _ = parser.parse_known_args()
    return args


def joint_model(cell, band_list, transforms, *, coupled: bool):
    """The joint model: the imaging ``cell``'s, with a regularization per band and, if ``coupled``,
    the colour regularization."""
    import autofit as af
    import autolens as al

    import _production_config as pc

    bands = list(dict.fromkeys(band_list))
    galaxies = cell["model"].galaxies
    sources = {bands[0]: galaxies.source}
    for band in bands[1:]:
        source = galaxies.source.copy()
        source.pixelization.regularization = pc.regularization_model(cell["preset"])
        sources[band] = source
    model = af.Collection(
        datasets=af.Collection(
            *[
                af.Collection(
                    galaxies=af.Collection(lens=galaxies.lens, source=sources[band]),
                    fields=cell["model"].fields,
                    dataset_model=transform,
                )
                for band, transform in zip(band_list, transforms, strict=True)
            ]
        )
    )
    if coupled:
        flux_scales = [af.LogUniformPrior(lower_limit=0.01, upper_limit=100.0) for _ in bands[1:]]
        model.cross_regularization = af.Collection(
            source=af.Model(al.reg.ColourDifference, flux_scale_list=[1.0, *flux_scales])
        )
    # A unit vector is ordered by prior creation, so the profiled draw starts with the imaging
    # cell's only if its priors come first.
    shared = [prior.id for prior in cell["model"].priors_ordered_by_id]
    if [prior.id for prior in model.priors_ordered_by_id][: len(shared)] != shared:
        raise RuntimeError("the imaging cell's priors do not come first in the joint model")
    return model


def load(profiling_root: Path, timer, *, memo="off", use_mixed_precision=False) -> dict:
    """The datasets, adapt images and joint model, in ``multi_dataset_joint_standard``'s format."""
    import autolens as al
    from simulators import multi_dataset_joint_colour as sim
    from simulators.imaging import INSTRUMENTS
    from simulators.multi_dataset_joint import transform_from

    import _production_config as pc
    from _profile_cli import auto_simulate_if_missing

    args = colour_args()
    reference_instrument = sim.BAND_INSTRUMENTS["F814W"]
    imaging_path = Path("dataset") / "imaging" / reference_instrument
    joint_path = Path("dataset") / DATASET / INSTRUMENT
    for path, dataset_type, instrument in (
        (imaging_path, "imaging", reference_instrument),
        (joint_path, DATASET, INSTRUMENT),
    ):
        auto_simulate_if_missing(
            path, dataset_type=dataset_type, instrument=instrument, workspace_root=profiling_root
        )

    exposures = sim.EXPOSURES[: 2 * args.exposures_per_band]
    band_list = [e["band"] for e in exposures]
    preset = pc.standard_size_preset(pc.STANDARD_FAMILY["delaunay"], reference_instrument)
    datasets, adapt_images, records = [], [], []
    for index in range(len(exposures)):
        band, suffix = sim.exposure_file(index)
        config = INSTRUMENTS[sim.BAND_INSTRUMENTS[band]]
        folder = imaging_path if index == 0 else joint_path / band
        with timer.section(f"production_data_{index}"):
            dataset = al.Imaging.from_fits(
                data_path=folder / f"data{suffix}.fits",
                psf_path=folder / f"psf{suffix}.fits",
                noise_map_path=folder / f"noise_map{suffix}.fits",
                pixel_scales=config["pixel_scale"],
                # The committed hst files predate the card which says how their rows are stored.
                orientation="native",
            )
            dataset = dataset.apply_mask(
                mask=al.Mask2D.circular(
                    shape_native=dataset.shape_native,
                    pixel_scales=dataset.pixel_scales,
                    radius=config["mask_radius"],
                )
            )
            dataset, adapt_image, record = pc.production_standard_data(
                dataset, folder, preset, sparse=None
            )
        datasets.append(dataset)
        # A band's regularization is computed from its first exposure.
        adapt_images.append(adapt_image if band not in band_list[:index] else None)
        records.append(record)

    mask_radius = INSTRUMENTS[reference_instrument]["mask_radius"]
    cell = pc.standard_jax_cell(
        "delaunay",
        reference_instrument,
        dataset=datasets[0],
        adapt_image=adapt_images[0],
        dataset_path=imaging_path,
        mask_radius=mask_radius,
        memo=memo,
        use_mixed_precision=use_mixed_precision,
    )
    coupled = not args.independent_bands
    return {
        "datasets": datasets,
        "band_list": band_list,
        "adapt_image": adapt_images[0],
        "other_adapt_images": adapt_images[1:],
        "data_record": records[0],
        "cell": cell,
        "model": joint_model(cell, band_list, map(transform_from, exposures), coupled=coupled),
        "mask_radius": mask_radius,
        "exposures": [dict(e) for e in exposures],
        "definition": (
            "design D12: AnalysisImagingJoint of HST F814W and F160W. Exposure 0 is the imaging "
            "standard cell of hst; every other exposure has the same production rules applied to "
            "its own data. One mesh, one source and one free AdaptSplit per band"
        ),
        "configuration": {
            "band_list": band_list,
            "exposures_per_band": args.exposures_per_band,
            "colour_regularization": "ColourDifference" if coupled else None,
            "image_pixels_masked_per_dataset": [int(d.data.shape[0]) for d in datasets],
            "pixel_scale_arcsec_per_dataset": [float(d.pixel_scales[0]) for d in datasets],
            "production_data_records": records,
        },
    }


CELL = mj.JointCell(VARIANT, INSTRUMENT, load)


def run_jax(cli, *, script_file: str, profiling_root: Path) -> Path:
    return mj.run_jax(cli, script_file=script_file, profiling_root=profiling_root, cell=CELL)


def run_numba(cli, thread_env: dict, *, script_file: str, profiling_root: Path) -> Path:
    return mj.run_numba(
        cli, thread_env, script_file=script_file, profiling_root=profiling_root, cell=CELL
    )


# --------------------------------------------------------------------------- breakdown


class _Matrices:
    """An inversion with its matrices replaced, so that they can be arguments of a jitted
    function."""

    def __init__(self, inversion, arrays):
        self._inversion = inversion
        self.__dict__.update(zip(MATRIX_NAMES, arrays, strict=True))

    def __getattr__(self, name):
        return getattr(self._inversion, name)


def dataset_inversions(fit) -> list:
    """Every dataset's own inversion on the shared mesh, without the joint solve."""
    preloads = fit.reference_preloads
    return [
        fit._fit_imaging_from(index=i, preloads=preloads).tracer_to_inversion.inversion
        for i in range(fit.total_datasets)
    ]


def matrices_of(inversions) -> list:
    return [tuple(getattr(inversion, name) for name in MATRIX_NAMES) for inversion in inversions]


def joint_inversion(inversions, plan, cross_regularization, xp):
    import autoarray as aa

    return aa.JointInversion(
        inversions, plan, cross_regularization_list=cross_regularization, xp=xp
    )


def _median_time(func, repeats: int):
    """``(median seconds, last result)`` of ``func``, after one call which is not counted."""
    import statistics

    func()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = func()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def _numpy_steps(fit_from, plans, repeats: int):
    """Eager timings. Each term is timed on one joint inversion in the order of
    :data:`JOINT_TERMS`, so a term does not pay for a factorization an earlier one made."""
    import statistics

    import numpy as np

    matrices_s, inversions = _median_time(
        lambda: _with_matrices(dataset_inversions(fit_from())), repeats
    )
    joint = {}
    for name, (plan, cross) in plans.items():
        times = {term: [] for term in JOINT_TERMS}
        for repeat in range(repeats + 1):
            inversion = joint_inversion(inversions, plan, cross, np)
            values = {}
            for term in JOINT_TERMS:
                t0 = time.perf_counter()
                values[term] = getattr(inversion, term)
                if repeat:
                    times[term].append(time.perf_counter() - t0)
        terms = {term: statistics.median(t) for term, t in times.items()}
        joint[name] = {"seconds": sum(terms.values()), "terms_s": terms, "values": values}
    return matrices_s, joint


def _with_matrices(inversions):
    matrices_of(inversions)
    return inversions


def _jax_steps(matrices_from, params, inversions, plans, repeats: int):
    """Jitted timings: the matrices as a function of the parameters, then the joint solve as a
    function of the matrices and the colour coefficient, so that neither is a constant."""
    import autolens as al
    import jax
    import jax.numpy as jnp

    matrices_jit = jax.jit(matrices_from)
    matrices_s, matrices = _median_time(
        lambda: jax.block_until_ready(matrices_jit(params)), repeats
    )
    joint = {}
    factorization = JOINT_TERMS[2:3]
    for name, (plan, cross) in plans.items():

        def solve(arrays_list, coefficient, terms=JOINT_TERMS, plan=plan, cross=cross):
            stubs = [_Matrices(i, a) for i, a in zip(inversions, arrays_list, strict=True)]
            traced = [al.reg.ColourDifference(coefficient, c.flux_scale_list) for c in cross]
            inversion = joint_inversion(stubs, plan, traced, jnp)
            return {term: getattr(inversion, term) for term in terms}

        solve_jit = jax.jit(solve, static_argnums=2)
        coefficient = jnp.asarray(float(cross[0].coefficient) if cross else 0.0)
        seconds, values = _median_time(
            lambda f=solve_jit, c=coefficient: jax.block_until_ready(f(matrices, c)), repeats
        )
        # One factorization of the joint system, to compare with the solve, which makes many.
        factorization_s, _ = _median_time(
            lambda f=solve_jit, c=coefficient: jax.block_until_ready(f(matrices, c, factorization)),
            repeats,
        )
        joint[name] = {
            "seconds": seconds,
            "terms_s": {factorization[0]: factorization_s},
            "values": values,
        }
    return matrices_s, joint


def run_breakdown(cli, *, numba: bool, script_file: str, profiling_root: Path) -> Path:
    """The breakdown row: the matrices of every dataset, then the joint solve and determinants,
    coupled and independent, from the same matrices."""
    import autoarray as aa
    import autolens as al
    import numpy as np

    from _production_config import iid_unit_vectors
    from _profile_cli import device_info_dict, resources_dict

    from . import timing

    mj._require_standard_size(cli, script_file, INSTRUMENT)
    if not cli.output_path:
        raise SystemExit(f"{script_file}: pass --output-path (the mirrored multi_dataset cell)")
    if colour_args().independent_bands:
        raise SystemExit(f"{script_file}: the breakdown times both couplings in one run")
    timer = timing.Timer()
    engine = "numba" if numba else "jax"
    route = "numba" if numba else ("w-tilde" if cli.use_sparse_operator else "dense mapping")
    mj._banner(script_file, CELL, route)
    base = load(
        profiling_root, timer, memo=cli.memo, use_mixed_precision=bool(cli.use_mixed_precision)
    )
    datasets, operator_s = mj.with_operator(
        base["datasets"],
        sparse="cpu" if numba else ("jax" if cli.use_sparse_operator else None),
        batch_size=cli.sparse_batch_size,
        timer=timer,
    )
    instance = mj.draw(base)[0]
    eager = mj.joint_analysis(base, datasets, instance, use_jax=False)
    plan = eager.solve_plan
    uncoupled = aa.JointSolvePlan(
        key_list_list=plan.key_list_list, representative_index_dict=plan.representative_index_dict
    )
    plans = {
        "coupled": (plan, [instance.cross_regularization.source]),
        "independent": (uncoupled, []),
    }
    repeats = colour_args().repeats
    if numba:
        matrices_s, joint = _numpy_steps(lambda: eager.fit_from(instance), plans, repeats)
    else:
        import jax.numpy as jnp

        model = base["model"]
        analysis = mj.joint_analysis(base, datasets, instance, use_jax=True)
        unit_vector = iid_unit_vectors(1, model.prior_count, base["cell"]["preset"])[0]

        def matrices_from(vector):
            fit = analysis.fit_from(model.instance_from_vector(vector=vector, xp=jnp))
            return matrices_of(dataset_inversions(fit))

        matrices_s, joint = _jax_steps(
            matrices_from,
            jnp.asarray(model.vector_from_unit_vector(unit_vector)),
            dataset_inversions(eager.fit_from(instance)),
            plans,
            repeats,
        )

    solved = np.asarray(joint["coupled"]["values"]["reconstruction"])
    steps = {
        "Ray-trace, map and build F, D and H (every dataset)": matrices_s,
        "Joint solve and determinants (coupled)": joint["coupled"]["seconds"],
    }
    value = float(eager.log_likelihood_function(instance=instance))
    row = {
        "autolens_version": al.__version__,
        "device": device_info_dict(),
        "resources": resources_dict(engine),
        "instrument": INSTRUMENT,
        "model": f"{VARIANT}_numba" if numba else VARIANT,
        "use_mixed_precision": bool(cli.use_mixed_precision),
        "n_datasets": len(datasets),
        "steps": steps,
        "total_step_by_step": sum(steps.values()),
        "joint_solve": {
            "coupled_s": joint["coupled"]["seconds"],
            "independent_s": joint["independent"]["seconds"],
            "coupled_over_independent": joint["coupled"]["seconds"]
            / joint["independent"]["seconds"],
            "coupled_terms_s": joint["coupled"]["terms_s"],
            "independent_terms_s": joint["independent"]["terms_s"],
            "parameters": int(solved.size),
            "zeros": int(np.sum(solved == 0.0)),
            "note": (
                "both from the same matrices; the total has the coupled one. The model images and "
                "chi-squareds are not a step: the measured cost of a call is the runtime row's. "
                "The JAX row's one term, the log determinant, is timed alone: it is the cost of a "
                "factorization, which the total already includes."
            ),
        },
        "configuration": mj.configuration(
            base,
            inversion_path="sparse_numba"
            if numba
            else ("sparse" if cli.use_sparse_operator else "dense"),
            operator_build_s=operator_s,
            n_repeats=repeats,
        ),
        "joint_log_likelihood_eager": value,
    }
    dict_path = Path(cli.output_path)
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.write_text(json.dumps(row, indent=2, default=float))
    mj._finish(
        row,
        dict_path,
        cli=cli,
        base=base,
        datasets=datasets,
        value=value,
        engine=engine,
        quantity=mj.PARITY_QUANTITY + "; the breakdown's value is an eager NumPy evaluation on the "
        "cell's route",
    )
    print(
        f"\n  matrices {matrices_s:.4f} s; joint solve coupled {joint['coupled']['seconds']:.4f} s, "
        f"independent {joint['independent']['seconds']:.4f} s"
    )
    return dict_path
