"""Shared drivers for the joint multi-dataset standard-size cell (joint-inversion 4b, #568).

A ``multi_dataset/delaunay_joint/euclid`` cell is one ``al.AnalysisImagingJoint`` likelihood of
:data:`N_DATASETS` exposures of one lens (design D12): their linear light and one Delaunay source
are solved together. ``multi_dataset/delaunay`` is the other route, a ``FactorGraphModel`` in which
every dataset solves for a source of its own.

- Exposure 0, the reference, IS phase 2a's imaging standard cell of the instrument
  (``_production_config.standard_jax_cell("delaunay", "euclid")``: Delaunay 1250 + 30 zeroed edge
  points, MGE lens light, free ``AdaptSplit``, production over-sampling and adapt image, iid
  draw 0).
- Exposures 1-3 have sub-pixel dithers, rolls spanning 0.5 degrees, and a PSF and noise of their
  own (``simulators/multi_dataset_joint.py``). They use exposure 0's over-sampling, so every
  exposure has the same cost structure. Their ``DatasetModel`` is fixed.
- The joint model shares every prior, so its parameter vector is the imaging cell's.

Drivers: :func:`run_jax`, :func:`run_numba` and :func:`run_breakdown`, as in
``multi_dataset_standard.py``. The breakdown is an estimate built from exposure 0's steps: those the
joint fit runs per exposure are counted ``N_DATASETS`` times, those it runs once are counted once
(:data:`SHARED_STEPS`). The measured cost is the runtime row's.

Parity: the same joint likelihood, evaluated eagerly with NumPy on the dense mapping route.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import runpy
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

VARIANT = "delaunay_joint"
INSTRUMENT = "euclid"
N_DATASETS = 4
PARITY_QUANTITY = (
    "the joint log evidence (AnalysisImagingJoint.log_likelihood_function, the figure of merit) at "
    "the standard cell's iid draw 0, vs its eager NumPy dense-mapping evaluation"
)
#: The steps of the imaging breakdowns (JAX, then numba) which a joint fit runs once, whatever the
#: number of exposures: the traced mesh, the regularization matrix, and the solve and determinants
#: of the summed curvature matrix. Every other step runs once per exposure.
SHARED_STEPS = frozenset(
    {
        "Ray-trace mesh grid",
        "Regularization matrix (H)",
        "Regularized reconstruction",
        "Regularization matrix H",
        "F + H",
        "Reconstruction solve (BLAS)",
        "log det (F+H) [Cholesky]",
        "log det H [Cholesky]",
        "Regularization term s'Hs",
        "Log evidence (figure of merit)",
    }
)


def multi_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    parser.add_argument("--n-datasets", type=int, default=N_DATASETS)
    args, _ = parser.parse_known_args()
    if not 1 <= args.n_datasets <= N_DATASETS:
        raise SystemExit(f"--n-datasets must be between 1 and {N_DATASETS}")
    return args


def joint_total(steps: dict[str, float], n_datasets: int) -> dict[str, float]:
    """The joint fit's estimated cost from exposure 0's ``steps`` (see :data:`SHARED_STEPS`)."""
    shared = sum(v for k, v in steps.items() if k in SHARED_STEPS)
    per_dataset = sum(v for k, v in steps.items() if k not in SHARED_STEPS)
    return {
        "shared_s": shared,
        "per_dataset_s": per_dataset,
        "total_s": shared + n_datasets * per_dataset,
    }


def _require_standard_size(cli, script: str, instrument: str = INSTRUMENT) -> None:
    if not cli.standard_size:
        raise SystemExit(
            f"{script}: this driver runs only the standard-size cell; pass --standard-size"
        )
    if (cli.instrument or instrument) != instrument:
        raise SystemExit(f"{script}: the joint cell is planned at {instrument} only")


# --------------------------------------------------------------------------- the cell


def load_base(profiling_root: Path, n: int, timer, *, memo="off", use_mixed_precision=False):
    """The exposures (without a sparse operator), the reference's adapt image and cell, and the
    joint model."""
    import autofit as af
    import autolens as al
    from simulators import multi_dataset_joint as sim
    from simulators.imaging import INSTRUMENTS

    import _production_config as pc
    from _profile_cli import auto_simulate_if_missing

    pixel_scale = INSTRUMENTS[INSTRUMENT]["pixel_scale"]
    mask_radius = INSTRUMENTS[INSTRUMENT]["mask_radius"]
    imaging_path = Path("dataset") / "imaging" / INSTRUMENT
    joint_path = Path("dataset") / "multi_dataset_joint" / INSTRUMENT
    for path, dataset_type in ((imaging_path, "imaging"), (joint_path, "multi_dataset_joint")):
        auto_simulate_if_missing(
            path,
            dataset_type=dataset_type,
            instrument=INSTRUMENT,
            workspace_root=profiling_root,
        )

    def load(folder, suffix=""):
        dataset = al.Imaging.from_fits(
            data_path=folder / f"data{suffix}.fits",
            psf_path=folder / f"psf{suffix}.fits",
            noise_map_path=folder / f"noise_map{suffix}.fits",
            pixel_scales=pixel_scale,
        )
        return dataset.apply_mask(
            mask=al.Mask2D.circular(
                shape_native=dataset.shape_native,
                pixel_scales=dataset.pixel_scales,
                radius=mask_radius,
            )
        )

    with timer.section("dataset_load"):
        reference = load(imaging_path)
        others = [load(joint_path, f"_{i}") for i in range(1, n)]
    preset = pc.standard_size_preset(pc.STANDARD_FAMILY["delaunay"], INSTRUMENT)
    with timer.section("production_data"):
        reference, adapt_image, data_record = pc.production_standard_data(
            reference, imaging_path, preset, sparse=None
        )
        others = [
            d.apply_over_sampling(
                over_sample_size_lp=reference.over_sample_size_lp,
                over_sample_size_pixelization=reference.over_sample_size_pixelization,
            )
            for d in others
        ]
    cell = pc.standard_jax_cell(
        "delaunay",
        INSTRUMENT,
        dataset=reference,
        adapt_image=adapt_image,
        dataset_path=imaging_path,
        mask_radius=mask_radius,
        memo=memo,
        use_mixed_precision=use_mixed_precision,
    )
    per_dataset = [
        af.Collection(**dict(cell["model"].items()), dataset_model=sim.dataset_model(i))
        for i in range(n)
    ]
    model = af.Collection(datasets=af.Collection(*per_dataset))
    if model.prior_count != cell["model"].prior_count:
        raise RuntimeError(
            f"the joint model has {model.prior_count} parameters, the imaging cell "
            f"{cell['model'].prior_count}: the exposures do not share every prior"
        )
    return {
        "datasets": [reference, *others],
        "adapt_image": adapt_image,
        "data_record": data_record,
        "cell": cell,
        "model": model,
        "mask_radius": mask_radius,
        "exposures": [dict(e) for e in sim.EXPOSURES[:n]],
        "definition": (
            "design D12: AnalysisImagingJoint of N exposures of one lens. Exposure 0 is the "
            "imaging standard cell; the others have fixed sub-pixel dithers and rolls, their own "
            "PSF and noise, and exposure 0's over-sampling"
        ),
    }


def _load_same_wavelength(profiling_root: Path, timer, *, memo="off", use_mixed_precision=False):
    return load_base(
        profiling_root,
        multi_args().n_datasets,
        timer,
        memo=memo,
        use_mixed_precision=use_mixed_precision,
    )


class JointCell(NamedTuple):
    """What the runtime drivers need to know about one joint cell.

    ``load`` takes ``(profiling_root, timer, *, memo, use_mixed_precision)`` and returns the dict
    :func:`load_base` describes. A multi-wavelength cell adds ``band_list`` and
    ``other_adapt_images``, the adapt image of every dataset after the reference (or None).
    """

    variant: str
    instrument: str
    load: Callable


SAME_WAVELENGTH = JointCell(VARIANT, INSTRUMENT, _load_same_wavelength)


def with_operator(datasets, *, sparse: str | None, batch_size: int, timer):
    """``(datasets, operator build seconds)``: each exposure with its own sparse operator."""
    if sparse is None:
        return datasets, None
    with timer.section("apply_sparse_operator"):
        if sparse == "cpu":
            out = [d.apply_sparse_operator_cpu() for d in datasets]
        else:
            out = [d.apply_sparse_operator(batch_size=int(batch_size)) for d in datasets]
    return out, timer.records[-1][1]


def joint_analysis(base, datasets, instance, *, use_jax: bool):
    """The joint analysis, ready to evaluate; the reference's adapt images give the mesh."""
    import autolens as al

    import _production_config as pc

    cell = base["cell"]
    adapt_images = pc.adapt_images_for(
        instance.datasets[0], cell["image_plane_mesh_grid"], base["adapt_image"]
    )
    other_adapt_images = [
        None if image is None else pc.adapt_images_for(instance.datasets[i], adapt_image=image)
        for i, image in enumerate(base.get("other_adapt_images", [None] * (len(datasets) - 1)), 1)
    ]
    analysis = al.AnalysisImagingJoint(
        dataset_list=datasets,
        band_list=base.get("band_list"),
        adapt_images_list=[adapt_images, *other_adapt_images],
        settings=cell["settings"],
        positions_likelihood_list=cell["positions_likelihood_list"],
        use_jax=use_jax,
    )
    analysis.modify_before_fit(paths=None, model=base["model"])
    return analysis


def draw(base, n: int = 1) -> list:
    """The preset's first ``n`` iid draws of the joint model (draw 0 is the imaging cell's)."""
    import _production_config as pc

    return pc.iid_instances(base["model"], n, base["cell"]["preset"])


def reference(base) -> dict:
    """The parity reference: the joint likelihood, eager NumPy on the dense mapping route."""
    import _production_config as pc

    t0 = time.perf_counter()
    instance = draw(base)[0]
    datasets = [pc.numpy_dense_twin(d) for d in base["datasets"]]
    analysis = joint_analysis(base, datasets, instance, use_jax=False)
    return {
        "log_likelihood": float(analysis.log_likelihood_function(instance=instance)),
        "total_s": time.perf_counter() - t0,
        "method": "the eager NumPy dense-mapping AnalysisImagingJoint(use_jax=False), without a "
        "sparse operator",
    }


def configuration(base, **extra) -> dict:
    cell, dataset = base["cell"], base["datasets"][0]
    return {
        "pixel_scale_arcsec": float(dataset.pixel_scales[0]),
        "mask_radius_arcsec": base["mask_radius"],
        "image_pixels_masked": int(dataset.data.shape[0]),
        "over_sampled_pixels": int(dataset.grids.lp.over_sampled.shape[0]),
        "source_pixels": int(cell["n_source_pixels"]),
        "source_pixels_requested": 1250,
        "standard_size": True,
        "production_preset": cell["record"],
        "production_data_record": base["data_record"],
        "regularization": cell["reg_provenance"],
        "memo_provenance": cell["memo_provenance"],
        "n_datasets": len(base["datasets"]),
        "exposures": base["exposures"],
        "multi_dataset_definition": base["definition"],
        **base.get("configuration", {}),
        **extra,
    }


def _finish(row, dict_path, *, cli, base, datasets, value, engine, quantity=PARITY_QUANTITY):
    """After every timed region: the witness, resources and the reference exposure's fit.png."""
    from _profile_cli import render_fit_png, resources_dict

    from .multi_dataset_standard import _write_witness

    try:
        ref = reference(base)
        row["parity_reference"] = ref
    except Exception as exc:  # noqa: BLE001 — a failed reference must not cost the row
        ref = None
        row["parity_reference"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        print(f"  WARNING: parity reference failed: {row['parity_reference']['error']}")
    _write_witness(
        dict_path.parent,
        value=value,
        ref=ref,
        autolens_version=str(row["autolens_version"]),
        use_mixed_precision=bool(cli.use_mixed_precision),
        quantity=quantity,
    )
    row["resources"] = resources_dict(engine)
    dict_path.write_text(json.dumps(row, indent=2, default=float))
    try:
        instance = draw(base)[0]
        fit = joint_analysis(base, datasets, instance, use_jax=False).fit_from(instance=instance)
        render_fit_png(fit.reference_fit, dict_path.parent, dataset_type="imaging", cli=cli)
    except Exception as exc:  # noqa: BLE001 — a figure must not cost the row
        print(f"  WARNING: [fit.png] eager fit failed: {type(exc).__name__}: {exc}")


def _banner(script_file, cell, route):
    print(
        f"--- {script_file} [multi_dataset {cell.variant} / {cell.instrument}] standard size, "
        f"{route} ---"
    )


# --------------------------------------------------------------------------- JAX runtime


def run_jax(
    cli, *, script_file: str, profiling_root: Path, cell: JointCell = SAME_WAVELENGTH
) -> Path:
    """The JAX runtime row (w-tilde with ``--sparse``, else dense mapping).

    The likelihood is jitted as a function of the parameter vector, as a search calls it, so the
    exposures' fixed transforms are compile-time constants.
    """
    import autolens as al
    import jax
    import jax.numpy as jnp
    from gradient import harness as gradient_harness

    from _production_config import iid_unit_vectors
    from _profile_cli import device_info_dict, resolve_output_paths, resources_dict

    from . import timing
    from .multi_dataset_standard import time_full_pipeline

    _require_standard_size(cli, script_file, cell.instrument)
    if not jax.config.x64_enabled:
        raise SystemExit("JAX x64 is off: export JAX_ENABLE_X64=True (fp32 truncation).")
    sparse = bool(cli.use_sparse_operator)
    timer = timing.Timer()
    jit_records: dict[str, dict] = {}
    load_start = list(os.getloadavg())
    _banner(script_file, cell, "w-tilde" if sparse else "dense mapping")
    base = cell.load(
        profiling_root, timer, memo=cli.memo, use_mixed_precision=cli.use_mixed_precision
    )
    n = len(base["datasets"])
    model = base["model"]
    datasets, operator_s = with_operator(
        base["datasets"],
        sparse="jax" if sparse else None,
        batch_size=cli.sparse_batch_size,
        timer=timer,
    )
    analysis = joint_analysis(base, datasets, draw(base)[0], use_jax=True)
    unit_vector = iid_unit_vectors(1, model.prior_count, base["cell"]["preset"])[0]
    params = jnp.asarray(model.vector_from_unit_vector(unit_vector))
    print(
        f"  preset {base['cell']['preset'].name}: {base['cell']['n_source_pixels']} source pixels, "
        f"{model.prior_count} free parameters, {n} exposures"
    )

    def full(vector):
        return analysis.log_likelihood_function(model.instance_from_vector(vector=vector, xp=jnp))

    if gradient_harness.gradient_requested():
        device = "gpu" if jax.default_backend() == "gpu" else "cpu"
        return gradient_harness.run_gradient(
            full,
            params,
            point=gradient_harness.POINT_IID_DRAW_0,
            dataset_type="multi_dataset",
            variant=cell.variant,
            instrument=cell.instrument,
            setup_id=f"jax_{device}_{'sparse' if sparse else 'dense'}_fp64",
            path=getattr(cli, "output_path", None),
            configuration=configuration(base),
        )

    print("\n--- Full pipeline: jax.jit(AnalysisImagingJoint.log_likelihood_function) ---")
    per_call, median, value, vmap = time_full_pipeline(
        full, params, timer=timer, jit_records=jit_records
    )
    summary: dict[str, Any] = {
        "autolens_version": al.__version__,
        "device": device_info_dict(),
        "resources": resources_dict("jax"),
        "instrument": cell.instrument,
        "model": cell.variant,
        "use_mixed_precision": bool(cli.use_mixed_precision),
        "n_datasets": n,
        "configuration": configuration(
            base,
            inversion_path="sparse" if sparse else "dense",
            sparse_batch_size=int(cli.sparse_batch_size) if sparse else None,
            operator_build_s=operator_s,
            host_load_avg_start=load_start,
            host_load_avg_end=list(os.getloadavg()),
        ),
        "log_likelihood_jit": value,
        "full_pipeline_single_jit": per_call,
        **median,
        "per_dataset_equivalent_s": per_call / n,
        "vmap": vmap,
        "jit_phases": jit_records,
    }
    dict_path, _chart = resolve_output_paths(
        cli,
        default_dir=profiling_root / "results" / "runtime" / "multi_dataset" / cell.variant,
        default_basename=f"{cell.variant}_likelihood_summary_{cell.instrument}_v{al.__version__}",
        hints=summary,
    )
    dict_path.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n  Row written: {dict_path}")
    _finish(summary, dict_path, cli=cli, base=base, datasets=datasets, value=value, engine="jax")
    return dict_path


# --------------------------------------------------------------------------- numba runtime


def _run_properties(cli, cell: JointCell, base, datasets) -> bool:
    """Run the likelihood checks (``scripts/misc/hazards``) instead of the timing, if ``--properties`` asks for them."""
    from hazards import property_cell

    if not property_cell.properties_requested():
        return False
    if not cli.output_path:
        raise SystemExit("--properties: pass --output-path")
    property_cell.run_properties(
        base["model"],
        property_cell.PerModelAnalysis(
            lambda instance: joint_analysis(base, datasets, instance, use_jax=False)
        ),
        property_cell.central_draw(base["model"]),
        point="central_draw",
        point_description="A draw from the central 20% of every prior",
        dataset_type="multi_dataset",
        variant=cell.variant,
        instrument=cell.instrument,
        setup_id="numba_cpu_sparse_fp64",
        path=cli.output_path,
        configuration=configuration(base, inversion_path="sparse_numba", use_jax=False),
    )
    return True


def run_numba(
    cli,
    thread_env: dict,
    *,
    script_file: str,
    profiling_root: Path,
    cell: JointCell = SAME_WAVELENGTH,
) -> Path:
    """The numba / NumPy runtime row: the warm median over the preset's iid stream."""
    import autolens as al
    import numba

    import _production_config as pc
    from _profile_cli import device_info_dict, resolve_output_paths, resources_dict

    from . import timing

    _require_standard_size(cli, script_file, cell.instrument)
    numba.set_num_threads(1)
    timer = timing.Timer()
    load_start = list(os.getloadavg())
    _banner(script_file, cell, "numba")
    base = cell.load(profiling_root, timer, memo=cli.memo)
    n = len(base["datasets"])
    datasets, operator_s = with_operator(
        base["datasets"], sparse="cpu", batch_size=cli.sparse_batch_size, timer=timer
    )
    if _run_properties(cli, cell, base, datasets):
        return Path(cli.output_path)
    n_instances = max(int(cli.n_instances), 2 + int(cli.cold_evals))
    per_eval, values = [], []
    print(f"\n--- iid stream: {n_instances} instances (0 = warm-up) ---")
    for i, instance in enumerate(draw(base, n_instances)):
        analysis = joint_analysis(base, datasets, instance, use_jax=False)
        t0 = time.perf_counter()
        value = float(analysis.log_likelihood_function(instance=instance))
        dt = time.perf_counter() - t0
        per_eval.append(dt)
        values.append(value)
        del analysis
        gc.collect()
        print(f"  [{i:>2}] {dt * 1e3:.1f} ms  log L {value!r}")
    stats = pc.timing_summary(per_eval, n_cold=int(cli.cold_evals))
    summary: dict[str, Any] = {
        "autolens_version": al.__version__,
        "device": device_info_dict(),
        "resources": resources_dict("numba"),
        "instrument": cell.instrument,
        "model": f"{cell.variant}_numba",
        "n_datasets": n,
        "configuration": configuration(
            base,
            inversion_path="sparse_numba",
            use_jax=False,
            n_instances=n_instances,
            thread_env=thread_env,
            numba_version=numba.__version__,
            numba_threads=1,
            operator_build_s=operator_s,
            host_load_avg_start=load_start,
            host_load_avg_end=list(os.getloadavg()),
        ),
        "full_pipeline_single_jit": stats["warm_iid_median_s"],
        "per_dataset_equivalent_s": stats["warm_iid_median_s"] / n,
        **stats,
        "log_likelihood_per_instance": values,
        "log_likelihood": values[0],
    }
    dict_path, _chart = resolve_output_paths(
        cli,
        default_dir=profiling_root
        / "results"
        / "runtime"
        / "multi_dataset"
        / f"{cell.variant}_numba",
        default_basename=f"{cell.variant}_numba_likelihood_summary_{cell.instrument}_v{al.__version__}",
        hints=summary,
    )
    dict_path.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n  warm iid median {stats['warm_iid_median_s']:.6f} s per joint call; row {dict_path}")
    _finish(
        summary, dict_path, cli=cli, base=base, datasets=datasets, value=values[0], engine="numba"
    )
    return dict_path


# --------------------------------------------------------------------------- breakdown


def run_breakdown(cli, *, numba: bool, script_file: str, profiling_root: Path) -> Path:
    """The breakdown row: the imaging breakdown of exposure 0, the joint total estimated from its
    steps (:func:`joint_total`), and an eager joint evaluation on the cell's route for the
    witness."""
    from . import timing

    _require_standard_size(cli, script_file)
    if not cli.output_path:
        raise SystemExit(f"{script_file}: pass --output-path (the mirrored multi_dataset cell)")
    n = multi_args().n_datasets
    imaging = Path(profiling_root) / "scripts" / "imaging" / "delaunay"
    target = imaging / ("likelihood_breakdown_numba.py" if numba else "likelihood_breakdown.py")
    argv, skip = [target.name], False
    for arg in sys.argv[1:]:
        if skip:
            skip = False
        elif arg == "--n-datasets":
            skip = True
        elif not arg.startswith("--n-datasets="):
            argv.append(arg)
    if cli.instrument is None:
        argv += ["--instrument", INSTRUMENT]
    print(f"--- {script_file}: {target.name} on exposure 0 (the {INSTRUMENT} imaging cell) ---")
    saved = sys.argv
    sys.argv = argv
    try:
        runpy.run_path(str(target), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    finally:
        sys.argv = saved
    dict_path = Path(cli.output_path)
    row = json.loads(dict_path.read_text())
    total = joint_total(row["steps"], n)
    row["total_step_by_step_reference_dataset"] = row.pop("total_step_by_step", None)
    row["total_step_by_step"] = total["total_s"]
    row["multi_dataset"] = {
        "n_datasets": n,
        **total,
        "shared_steps": sorted(SHARED_STEPS & set(row["steps"])),
        "rule": (
            "an estimate from exposure 0's steps: the shared steps are counted once, the others "
            "n_datasets times. 'steps' are exposure 0's; the measured cost is the runtime row's."
        ),
    }
    row["n_datasets"] = n

    timer = timing.Timer()
    base = load_base(profiling_root, n, timer, use_mixed_precision=bool(cli.use_mixed_precision))
    datasets, _ = with_operator(
        base["datasets"],
        sparse="cpu" if numba else ("jax" if cli.use_sparse_operator else None),
        batch_size=cli.sparse_batch_size,
        timer=timer,
    )
    instance = draw(base)[0]
    analysis = joint_analysis(base, datasets, instance, use_jax=False)
    with timer.section("eager_joint"):
        value = float(analysis.log_likelihood_function(instance=instance))
    row["joint_log_likelihood_eager"] = value
    row["configuration"] = {**row.get("configuration", {}), **configuration(base)}
    _finish(
        row,
        dict_path,
        cli=cli,
        base=base,
        datasets=datasets,
        value=value,
        engine="numba" if numba else "jax",
        quantity=PARITY_QUANTITY + "; the breakdown's value is an eager NumPy evaluation on the "
        "cell's route, after exposure 0's timed steps",
    )
    print(
        f"\n  joint estimate: {total['shared_s']:.6f} s shared + {n} x "
        f"{total['per_dataset_s']:.6f} s = {total['total_s']:.6f} s; eager joint {value!r}"
    )
    return dict_path
