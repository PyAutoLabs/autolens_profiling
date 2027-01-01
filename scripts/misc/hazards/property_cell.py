"""Run the six property checks on a real cell and write its ``properties.json``.

A runtime script's ``--properties`` branch builds the cell's likelihood exactly as its timing row
does, then calls :func:`run_properties` and exits, as ``--gradient`` does with
``gradient/harness.py``. The checks are in ``properties.py`` and the file format, tolerances and
verdicts in ``tooling/property_witness.py``.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import properties
from .properties import Likelihood, Mock, Parameters, harness, pw

#: How each kind of likelihood shows that it declined a model (recorded in the witness).
REJECTION_RULES = {
    "jax": "A model that breaks one of the model's assertions, or that NumPy declines to build. "
    "Compiled JAX code cannot decline a model, so one the NumPy likelihood would decline only while "
    "it is evaluated may be NaN here, and counted as a failure, or finite, and not noticed. An error "
    "inside a callback is counted as a failure of the model that caused it.",
    "numba": "A model that breaks one of the model's assertions, or for which the model or the "
    "likelihood raised FitException. One raised from another error is counted as a failure.",
}


def dataset_noise(noise_map, unit: str) -> dict:
    """The one noise level of the dataset a cell fits, for its mocks (``Mock.noise``)."""
    sigmas = np.unique(np.asarray(noise_map, dtype=float))
    if len(sigmas) != 1:
        raise ValueError(f"the mocks need one noise level, but the dataset has {len(sigmas)}")
    return {"sigma": float(sigmas[0]), "unit": unit, "source": "the dataset the cell fits"}


def properties_requested(argv=None) -> bool:
    """Whether the run was asked for the property checks instead of its timing row."""
    return "--properties" in (sys.argv if argv is None else argv)


def at_truth(argv=None) -> bool:
    """Whether ``--at-truth`` asked for the exact truth instead of the cell's ordinary point."""
    return "--at-truth" in (sys.argv if argv is None else argv)


def point_seed(default: int, argv=None) -> int:
    """The seed of the ordinary point: ``--point-seed=N``, or the cell's own ``default``."""
    given = [a.split("=")[1] for a in (sys.argv if argv is None else argv) if "--point-seed=" in a]
    return int(given[0]) if given else default


def parameters_from(model) -> Parameters:
    """The free parameters of a PyAutoFit model, in the order of its parameter vector."""
    n = model.total_free_parameters
    low, middle, high = (
        np.asarray(model.vector_from_unit_vector([u] * n), dtype=float)
        for u in (0.1587, 0.5, 0.8413)
    )
    if not np.isfinite([low, middle, high]).all():
        raise ValueError("a prior has no finite width")
    return Parameters(
        # One name per free parameter: ``model.paths`` repeats a prior that profiles share (an MGE).
        names=tuple(".".join(path) for path in model.unique_prior_paths),
        limits=tuple(tuple(map(float, p.limits)) for p in model.priors_ordered_by_id),
        widths=tuple(((high - low) / 2.0).tolist()),
        from_unit=model.vector_from_unit_vector,
    )


class PerModelAnalysis:
    """The likelihood of a cell that builds a new analysis for every model.

    The pixelized imaging cells do, because their adapt images are keyed on the model's own source
    galaxy. ``analysis_for`` is the cell's function from an instance to its analysis.
    """

    def __init__(self, analysis_for):
        self.analysis_for = analysis_for

    def log_likelihood_function(self, instance):
        return self.analysis_for(instance).log_likelihood_function(instance=instance)


#: The lens the simulated images have (``simulators/imaging.py``), by the end of each path. The
#: lens light is fitted by an MGE, so its centre and shape are those of the simulated bulge.
IMAGING_TRUTH = {
    "bulge.centre.0": 0.0,
    "bulge.centre.1": 0.0,
    "bulge.ell_comps.0": 0.05263157894736842,
    "bulge.ell_comps.1": 0.0,
    "mass.centre.0": 0.0,
    "mass.centre.1": 0.0,
    "mass.einstein_radius": 1.6,
    "mass.ell_comps.0": 0.05263157894736842,
    "mass.ell_comps.1": 0.0,
    "shear.gamma_1": 0.05,
    "shear.gamma_2": 0.05,
}
#: The light of the simulated source, for the cells that fit it with an MGE.
IMAGING_SOURCE_TRUTH = {
    "bulge.centre.0": 0.0,
    "bulge.centre.1": 0.0,
    "bulge.ell_comps.0": 0.09622504486493764,
    "bulge.ell_comps.1": -0.05555555555555551,
}


def imaging_truth_vector(model) -> list[float]:
    """The true lens of the simulated images. Regularization has no truth, so it stays at the
    median of its prior."""
    vector = []
    medians = model.physical_values_from_prior_medians
    for path, median in zip(model.unique_prior_paths, medians, strict=True):
        profile = next((p for p in ("bulge", "mass", "shear") if p in path), None)
        if profile is None:
            if "regularization" not in path:
                raise ValueError(f"no true value for {'.'.join(path)}")
            vector.append(float(median))
            continue
        # A tuple's path is ("ell_comps", "ell_comps_0"), a single value's ("einstein_radius",).
        name = path[-1]
        pair, _, index = name.rpartition("_")
        key = f"{pair}.{index}" if pair in ("centre", "ell_comps") else name
        truth = IMAGING_SOURCE_TRUTH if "source" in path else IMAGING_TRUTH
        vector.append(truth[f"{profile}.{key}"])
    return vector


def imaging_point(model, offset: float = 0.003, seed: int | None = None) -> list[float]:
    """A model near the true one, each lens parameter moved by about ``offset`` prior widths.

    The true lens is exactly at the centre of the image, which makes some source coordinates equal. A
    rectangular mesh that ranks them steps there, which no model a search draws would see.
    """
    seed = point_seed(0) if seed is None else seed
    truth = np.array(imaging_truth_vector(model))
    widths = np.array(parameters_from(model).widths)
    moved = truth + offset * widths * np.random.default_rng(seed).normal(size=len(truth))
    fixed = ["regularization" in path for path in model.unique_prior_paths]
    return np.where(fixed, truth, moved).tolist()


#: The light of the simulated interferometer source (``simulators/interferometer.py``). Its lens and shear
#: are those of ``IMAGING_TRUTH``.
INTERFEROMETER_SOURCE_TRUTH = {
    **IMAGING_SOURCE_TRUTH,
    "bulge.centre.0": 0.1,
    "bulge.centre.1": 0.1,
}


def interferometer_point(
    model, offset: float = 0.2, seed: int | None = None, truth: bool | None = None
) -> list[float]:
    """A model of the simulated visibilities, each lens and light parameter moved by ``offset`` prior
    widths times a normal draw. ``--at-truth`` gives the true model itself.

    The mesh and the regularization have no truth, so they stay at the medians of their priors.
    """
    truth = at_truth() if truth is None else truth
    seed = point_seed(0) if seed is None else seed
    draw = np.random.default_rng(seed).normal(size=model.total_free_parameters)
    widths, medians = parameters_from(model).widths, model.physical_values_from_prior_medians
    vector = []
    for path, median, width, d in zip(model.unique_prior_paths, medians, widths, draw, strict=True):
        profile = next((p for p in ("bulge", "mass", "shear") if p in path), None)
        if profile is None:
            if not {"regularization", "mesh"} & set(path):
                raise ValueError(f"no true value for {'.'.join(path)}")
            vector.append(float(median))
            continue
        pair, _, index = path[-1].rpartition("_")
        key = f"{pair}.{index}" if pair in ("centre", "ell_comps") else path[-1]
        values = INTERFEROMETER_SOURCE_TRUTH if "source" in path else IMAGING_TRUTH
        value = values[f"{profile}.{key}"]
        vector.append(float(value if truth else value + offset * width * d))
    return vector


def interferometer_point_labels(offset: float = 0.2) -> dict:
    """The ``point`` and ``point_description`` of :func:`interferometer_point`."""
    if at_truth():
        return {
            "point": "simulator_truth",
            "point_description": "The simulated lens (and source light, if it is fitted); mesh and "
            "regularization at their prior medians",
        }
    return {
        "point": "near_simulator_truth",
        "point_description": f"As the simulated model, each lens and light parameter moved by {offset} "
        f"prior widths times a normal draw (seed {point_seed(0)}); mesh and regularization at their "
        "prior medians",
    }


def central_draw(model, seed: int | None = None) -> list[float]:
    """A model from the central 20% of every prior, as draw 0 of the group cells is.

    Where the priors sit on a symmetric truth, their medians are a special point that no search draws.
    """
    seed = point_seed(235) if seed is None else seed
    unit = np.random.default_rng(seed).uniform(0.4, 0.6, size=model.total_free_parameters)
    return [float(v) for v in model.vector_from_unit_vector(unit.tolist())]


def _accepts(model, build: bool = False):
    """The model's own assertions, which ``Fitness`` applies outside the likelihood on JAX.

    ``build`` also builds the instance on NumPy, whose profiles decline bad parameters (such as
    elliptical components of 1 or more) by raising ``FitException``. JAX gives those a value.
    """
    from autofit.exc import FitException

    assertions = model.gathered_assertions()

    def accepts(theta) -> bool:
        if assertions and not model.assertions_satisfied_from_vector(
            vector=theta, assertions=assertions
        ):
            return False
        if build:
            try:
                model.instance_from_vector(vector=list(theta), ignore_assertions=True)
            except FitException:
                raise
            except Exception:  # NumPy cannot say, so ask the likelihood itself
                pass
        return True

    return accepts


def jax_likelihood(model, analysis) -> Likelihood:
    """The jitted ``analysis.log_likelihood_function`` of the free-parameter vector."""
    import jax
    import jax.numpy as jnp
    from autofit.exc import FitException

    def f(vector):
        # JAX runs this Python only while it traces, so an error here is not about one model. An
        # error inside a callback (Delaunay's qhull runs in one) is, and is not raised here.
        try:
            return analysis.log_likelihood_function(
                instance=model.instance_from_vector(vector=vector, ignore_assertions=True, xp=jnp)
            )
        except Exception as exc:
            raise properties.TraceFailed("the likelihood cannot be traced") from exc

    gradient = jax.jit(jax.grad(f))
    batch = jax.jit(jax.vmap(f))
    call = jax.jit(f)
    return Likelihood(
        call=lambda theta: call(jnp.asarray(theta)),
        batch=lambda thetas: batch(jnp.asarray(thetas)),
        # A new function object, so JAX traces and compiles it again.
        fresh=lambda: (lambda again: lambda t: again(jnp.asarray(t)))(jax.jit(lambda v: f(v))),
        gradient=lambda theta: gradient(jnp.asarray(theta)),
        accepts=_accepts(model, build=True),
        accepts_types=(FitException,),
    )


class SummedAnalysis:
    """The analyses of several datasets as one, summed as a factor graph sums its factors."""

    def __init__(self, analyses):
        self.analyses = list(analyses)

    def log_likelihood_function(self, instance):
        shared = next(
            (s for a in self.analyses if (s := a.shared_state_from(instance)) is not None), None
        )
        extra = {} if shared is None else {"shared": shared}
        return sum(a.log_likelihood_function(instance=instance, **extra) for a in self.analyses)


def host_likelihood(model, analysis) -> Likelihood:
    """The NumPy or numba ``analysis.log_likelihood_function``, one model at a time."""
    from autofit.exc import FitException

    return Likelihood(
        call=lambda theta: analysis.log_likelihood_function(
            instance=model.instance_from_vector(vector=list(theta), ignore_assertions=True)
        ),
        accepts=_accepts(model),
        rejection_types=(FitException,),
    )


#: The unit of the prior-width slices: a slice's step of 1 moves a parameter by this many prior
#: widths, so the wide and narrow windows reach up to 0.2 and 0.002 of a width.
PRIOR_WIDTH_UNIT = 10.0


def prior_width_slices(likelihood: Likelihood, parameters: Parameters, theta, *, point) -> dict:
    """The smoothness check along directions that move every parameter in proportion to its prior.

    The standard directions scale with a parameter's value, so one large parameter (a velocity
    dispersion of 212) takes nearly all of the move and the others are hardly tested.

    A parameter whose prior stays above zero (a log-uniform coefficient) has a width far larger than
    a typical value, so a slice would take it below zero. Its width is capped at half its value.
    """
    theta = np.asarray(theta, dtype=np.float64)
    widths, lowest = np.asarray(parameters.widths), np.array([low for low, _ in parameters.limits])
    positive = np.isfinite(lowest) & (lowest > 0)
    scale = PRIOR_WIDTH_UNIT * np.where(positive, np.minimum(widths, np.abs(theta) / 2), widths)
    batch = likelihood.batch
    scaled = Likelihood(
        call=lambda u: likelihood.call(theta + scale * np.asarray(u)),
        batch=batch and (lambda us: batch(theta + scale * np.asarray(us))),
        accepts=likelihood.accepts and (lambda u: likelihood.accepts(theta + scale * u)),
        rejection_types=likelihood.rejection_types,
        accepts_types=likelihood.accepts_types,
    )
    n = len(theta)
    units = Parameters(
        names=parameters.names,
        limits=((-np.inf, np.inf),) * n,
        widths=(1.0 / PRIOR_WIDTH_UNIT,) * n,
        from_unit=parameters.from_unit,
    )
    return properties.smoothness(scaled, units, np.zeros(n), point=point)


def prior_place(parameters: Parameters, theta) -> np.ndarray:
    """Where each value of ``theta`` sits in its own prior, from 0 to 1 (by bisection)."""
    theta = np.asarray(theta, dtype=np.float64)
    low, high = np.zeros(len(theta)), np.ones(len(theta))
    for _ in range(60):
        middle = (low + high) / 2.0
        below = np.asarray(parameters.from_unit(middle.tolist()), dtype=np.float64) < theta
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return (low + high) / 2.0


def prior_place_line(parameters: Parameters, theta, v):
    """The model at ``t``: every parameter ``10 * t * v`` standard deviations further into its prior.

    For a Gaussian prior this is the line of ``prior_width_slices``. For any other it follows the prior,
    so a log-uniform parameter moves in its logarithm and none ever leaves its limits.
    """
    from scipy.special import ndtr, ndtri

    start = ndtri(prior_place(parameters, theta))
    return lambda t: np.asarray(
        parameters.from_unit(ndtr(start + PRIOR_WIDTH_UNIT * t * np.asarray(v)).tolist()),
        dtype=np.float64,
    )


def prior_place_slices(likelihood: Likelihood, parameters: Parameters, theta, *, point) -> dict:
    """The smoothness check along lines that stay inside the prior (:func:`prior_place_line`)."""
    n = len(theta)
    along = Likelihood(
        call=lambda u: likelihood.call(prior_place_line(parameters, theta, u)(1.0)),
        batch=likelihood.batch
        and (
            lambda us: likelihood.batch(
                np.array([prior_place_line(parameters, theta, u)(1.0) for u in us])
            )
        ),
        accepts=likelihood.accepts
        and (lambda u: likelihood.accepts(prior_place_line(parameters, theta, u)(1.0))),
        rejection_types=likelihood.rejection_types,
        accepts_types=likelihood.accepts_types,
    )
    units = Parameters(
        names=parameters.names,
        limits=((-np.inf, np.inf),) * n,
        widths=(1.0 / PRIOR_WIDTH_UNIT,) * n,
        from_unit=parameters.from_unit,
    )
    return properties.smoothness(along, units, np.zeros(n), point=point)


def witness(
    probes: dict,
    *,
    parameters: Parameters,
    theta,
    point: str,
    point_description: str,
    backend: str,
    dataset_type: str,
    variant: str,
    instrument: str,
    setup_id: str,
    host: str,
    autolens_version: str,
    device: dict,
    resources: dict | None = None,
    configuration: dict | None = None,
) -> dict:
    """The ``properties.json`` document, checked against its own rules."""
    doc = {
        "schema": pw.SCHEMA,
        "version": pw.VERSION,
        "likelihood": {"dataset_type": dataset_type, "variant": variant},
        "instrument": instrument,
        "setup_id": setup_id,
        "host_class": host,
        "backend": backend,
        "autolens_version": autolens_version,
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.gethostname(),
        "device": device,
        "resources": resources,
        "configuration": configuration or {},
        "rejection_rule": REJECTION_RULES[backend],
        "tolerances": pw.tolerance_snapshot(),
        "points": [
            {
                "id": point,
                "description": point_description,
                "values": dict(zip(parameters.names, map(float, theta))),
            }
        ],
        "parameterisation": {
            "id": "free_parameters",
            "description": "The model's free parameters, in physical units",
            "n_parameters": len(parameters.names),
        },
        "probes": probes,
    }
    errors = pw.validate(doc)
    if errors:
        raise ValueError("invalid properties witness: " + "; ".join(errors))
    return doc


def summary(doc: dict) -> str:
    return "\n".join(
        f"  {name:<17} {probe['status']:<13} {probe['reason']} [{probe['elapsed_s']:.1f} s]"
        for name, probe in doc["probes"].items()
    )


def floor_mge_widths(model, floor: float, galaxy: str | None = None) -> None:
    """Space the Gaussian widths of every MGE from ``floor`` instead of its smallest width.

    ``galaxy`` limits it to the galaxy of that name (such as ``lens`` or ``source``).
    """
    import autogalaxy as ag

    part = model if galaxy is None else getattr(model.galaxies, galaxy)
    for _, basis in part.model_tuples_with_type(ag.lp_basis.Basis):
        gaussians = list(basis.profile_list)
        # Bases that share one ladder repeat it, so each distinct width is moved once.
        ladder = sorted({float(g.sigma) for g in gaussians})
        moved = dict(zip(ladder, np.geomspace(floor, ladder[-1], len(ladder)).tolist()))
        for gaussian in gaussians:
            gaussian.sigma = moved[float(gaussian.sigma)]


#: The parameters walked in the slower cells, one of each kind.
STEP_HUNT_KINDS = (
    ("source", "centre_0"),
    ("source", "ell_comps_0"),
    ("lens_0.bulge", "centre_0"),
    ("lens_0.mass", "einstein_radius"),
    ("shear", "gamma_1"),
)


def _run_step_hunt(likelihood, parameters, theta, *, point, floor, path) -> Path:
    """``--step-hunt``: ``step_hunt.py`` along the parameters, written to ``path``."""
    from . import step_hunt

    def evaluate(models):
        return [np.nan if o.value is None else o.value for o in likelihood.evaluate_many(models)]

    along = [a.split("=")[1] for a in sys.argv if a.startswith("--along-direction=")]
    if along:
        # One of the standard slices' directions, over the wide window.
        d, reach = int(along[0]), properties.fd_sweep.SLICE_WINDOWS["wide"][0]
        theta_np = np.asarray(theta, dtype=float)
        v = list(harness.unit_directions(theta_np, harness.gw.FD_SEED))[d]
        rows = step_hunt.hunt(
            lambda xs: evaluate(theta_np + xs * v), [0.0], [reach], [f"direction {d}"]
        )
    else:
        only = None
        if len(parameters.names) > 10:
            only = [
                name
                for name in parameters.names
                if any(part in name and name.endswith(end) for part, end in STEP_HUNT_KINDS)
            ]
        # A cell without those parameters (a cluster) is walked along all of them.
        rows = step_hunt.hunt(
            evaluate, theta, parameters.widths, parameters.names, only=only or None
        )
    doc = {
        "point": point,
        "values": dict(zip(parameters.names, map(float, theta))),
        "sigma_floor_arcsec": floor,
        "rule": {k: getattr(step_hunt, k) for k in ("REACH", "POINTS", "STEP", "SHARP", "FINEST")},
        "parameters": rows,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    return path


def _write_extra_slices(likelihood, parameters, theta, point, configuration, target: Path) -> None:
    """The slices that ``--prior-width-slices`` and ``--prior-place-slices`` ask for, beside ``target``."""
    for flag, take in (
        ("--prior-width-slices", prior_width_slices),
        ("--prior-place-slices", prior_place_slices),
    ):
        if flag not in sys.argv:
            continue
        slices = take(likelihood, parameters, theta, point=point)
        name = flag.strip("-").replace("-", "_")
        extra = target.with_name(f"{target.stem}_{name}.json")
        values = dict(zip(parameters.names, map(float, theta)))
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text(
            json.dumps(
                {
                    "points": [{"id": point, "values": values}],
                    "configuration": configuration or {},
                    "smoothness": slices,
                },
                indent=1,
            )
            + "\n"
        )
        print(f"  {name}: {[s['class'] for s in slices['details']['slices']]}: {extra}")


def run_properties(
    model,
    analysis,
    theta,
    *,
    point: str,
    point_description: str,
    dataset_type: str,
    variant: str,
    instrument: str,
    setup_id: str,
    mock: Mock | None = None,
    path: Path | None = None,
    configuration: dict | None = None,
) -> Path | None:
    """Check ``analysis``'s likelihood of ``model`` at ``theta`` and write ``properties.json``.

    The backend is the one ``setup_id`` names, and a numba result describes the numba likelihood
    only. ``path`` is the file to write (``--output-path``). Without it the file goes under the
    gitignored ``output/properties_local/``, never over ``results/``.
    """
    import autolens as al

    root = Path(__file__).resolve().parents[3]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from _profile_cli import device_info_dict, resources_dict

    backend = setup_id.split("_")[0]
    if backend not in pw.BACKENDS:
        raise SystemExit(f"--properties: {setup_id} names no backend in {pw.BACKENDS}")
    if "_mixed" in setup_id:
        raise SystemExit("--properties measures fp64 only; drop --use-mixed-precision")
    if backend == "jax":
        import jax

        if not jax.config.x64_enabled:
            raise SystemExit("--properties measures fp64 only: export JAX_ENABLE_X64=True")
    print(f"\n--- Likelihood properties [{dataset_type}/{variant}, {instrument}, {backend}] ---")
    floor = (
        float(sys.argv[sys.argv.index("--sigma-floor") + 1])
        if "--sigma-floor" in sys.argv
        else None
    )
    if floor is not None:
        only = [a.split("=")[1] for a in sys.argv if a.startswith("--sigma-floor-galaxy=")]
        galaxy = only[0] if only else None
        floor_mge_widths(model, floor, galaxy=galaxy)
        changed = {"sigma_floor_arcsec": floor, "sigma_floor_galaxy": galaxy or "every galaxy"}
        configuration = {**(configuration or {}), **changed}
    parameters = parameters_from(model)
    likelihood = (jax_likelihood if backend == "jax" else host_likelihood)(model, analysis)
    if "--step-hunt" in sys.argv:
        return _run_step_hunt(likelihood, parameters, theta, point=point, floor=floor, path=path)
    if "--only-extra-slices" in sys.argv:  # without the six checks
        target = Path(path)
        _write_extra_slices(likelihood, parameters, theta, point, configuration, target)
        return target
    probes = properties.run_checks(
        likelihood,
        parameters,
        theta,
        point=point,
        backend=backend,
        mock=mock,
        family=dataset_type,
    )
    device = device_info_dict()
    host = Path(path).parent.name if path is not None else harness.host_class(device)
    cell = (
        Path(path).parent
        if path is not None
        else harness.cell_dir(
            root / "output" / "properties_local",
            dataset_type=dataset_type,
            variant=variant,
            instrument=instrument,
            setup_id=setup_id,
            host=host,
        )
    )
    doc = witness(
        probes,
        parameters=parameters,
        theta=theta,
        point=point,
        point_description=point_description,
        backend=backend,
        dataset_type=dataset_type,
        variant=variant,
        instrument=instrument,
        setup_id=setup_id,
        host=host,
        autolens_version=al.__version__,
        device=device,
        resources=resources_dict(backend),
        configuration=configuration,
    )
    print(summary(doc))
    if os.environ.get("AUTOLENS_PROFILING_SMOKE") == "1":
        return None
    cell.mkdir(parents=True, exist_ok=True)
    target = cell / pw.FILENAME
    target.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    print(f"  {pw.FILENAME}: {target}")
    _write_extra_slices(likelihood, parameters, theta, point, doc["configuration"], target)
    return target
