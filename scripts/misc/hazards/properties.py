"""Six standard checks of one likelihood, on plain callables (autolens_profiling#570).

========================  ===========  =====================================================
Check                     Evaluations  Question
========================  ===========  =====================================================
``repeatability``         30           Same answer again, freshly compiled and in a batch?
``prior_finite``          256          A finite value for models drawn from the prior?
``parameter_limits``      4 per limit  A finite value at and just inside each prior limit?
                          pair
``smoothness``            246          Smooth along three directions, at two window sizes?
``mock_truth``            32           Expected chi-squared at the true model, over noise?
``local_shape``           2 gradients  Which parameters does the likelihood constrain least?
                          a parameter
========================  ===========  =====================================================

The checks measure; ``tooling/property_witness.py`` holds the tolerances and gives the verdicts.
``property_cell.py`` runs them on a real cell. Nothing here imports JAX or a PyAuto library.

The likelihood is the analysis's own ``log_likelihood_function``, never PyAutoFit's ``Fitness``,
which returns one value for a rejected model, a NaN and an infinity. Every evaluation is one of:

- **a value**: a finite log-likelihood;
- **rejected**: the likelihood declined the model. Either ``Likelihood.accepts`` says so (the
  model's assertions), or the call raised one of ``Likelihood.rejection_types``. An exception of
  those types raised *from* another kind of error is a failure: the NumPy analyses wrap every
  error, a ``LinAlgError`` included, in ``FitException``;
- **a failure**: NaN, an infinity, or any other exception.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._measure import error_curve_measurement, prior_mass_measurement, wilson_interval

_MISC = Path(__file__).resolve().parents[1]
for _path in (_MISC, _MISC / "tooling"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import property_witness as pw  # noqa: E402
from gradient import fd_sweep, harness  # noqa: E402

SEED = 20261222
PRIOR_DRAWS = 256
BATCH = 32
REPEAT_DRAWS = 5
MOCKS = 32
#: How far inside a prior limit the second evaluation sits, as a fraction of the prior's width.
LIMIT_INSET = 1.0e-6
#: The gradient step of the Hessian, as a fraction of the prior's width.
HESSIAN_STEP = 1.0e-3

VALUE, REJECTED, NAN, INFINITE, EXCEPTION = "value", "rejected", "nan", "infinite", "exceptions"
#: A gradient with a non-finite entry.
BAD_GRADIENT = "gradients"


@dataclass(frozen=True)
class Outcome:
    """What one evaluation gave."""

    kind: str
    value: float | None = None
    message: str | None = None


@dataclass(frozen=True)
class Likelihood:
    """A log-likelihood of a parameter vector, and the other ways to call it.

    ``batch`` maps an ``(n, d)`` array to ``n`` values. ``fresh`` returns a newly compiled copy of
    ``call``. ``gradient`` returns the ``d`` derivatives. Each is None when there is no such route.
    """

    call: Callable
    batch: Callable | None = None
    fresh: Callable | None = None
    gradient: Callable | None = None
    accepts: Callable | None = None
    rejection_types: tuple = ()

    def _raised(self, exc: Exception) -> Outcome:
        chain = [exc]
        while chain[-1].__cause__ is not None:
            chain.append(chain[-1].__cause__)
        declined = all(isinstance(e, self.rejection_types) for e in chain)
        message = " from ".join(f"{type(e).__name__}: {e}" for e in chain)
        return Outcome(REJECTED if declined else EXCEPTION, message=message[:300])

    def attempt(self, operation) -> Outcome:
        """The outcome of ``operation()``, which returns a log-likelihood."""
        try:
            value = float(operation())
        except Exception as exc:  # the exception is what is being measured
            return self._raised(exc)
        if np.isnan(value):
            return Outcome(NAN)
        return Outcome(VALUE, value) if np.isfinite(value) else Outcome(INFINITE)

    def _declined(self, theta) -> Outcome | None:
        """The outcome when ``accepts`` settles it before the likelihood is called."""
        if self.accepts is None:
            return None
        try:
            return None if self.accepts(theta) else Outcome(REJECTED, message="assertion failed")
        except Exception as exc:
            return self._raised(exc)

    def evaluate(self, theta, call: Callable | None = None) -> Outcome:
        call = self.call if call is None else call
        return self._declined(theta) or self.attempt(lambda: call(theta))

    def evaluate_many(self, thetas) -> list[Outcome]:
        """Outcomes of many models, in batches of one size when there is a batch route."""
        thetas = np.asarray(thetas, dtype=np.float64)
        if self.batch is None:
            return [self.evaluate(t) for t in thetas]
        out = []
        for start in range(0, len(thetas), BATCH):
            chunk = thetas[start : start + BATCH]
            padded = np.concatenate([chunk, np.repeat(chunk[-1:], BATCH - len(chunk), axis=0)])
            try:
                values = np.asarray(self.batch(padded), dtype=np.float64)[: len(chunk)]
            except Exception:  # one bad model can stop a batch, so ask one at a time
                out += [self.evaluate(t) for t in chunk]
                continue
            out += [self._declined(t) or self.attempt(lambda v=v: v) for t, v in zip(chunk, values)]
        return out


@dataclass(frozen=True)
class Parameters:
    """The free parameters: their names, prior limits, widths and prior transform."""

    names: tuple
    limits: tuple
    #: Half the central 68% range of each prior.
    widths: tuple
    from_unit: Callable = field(repr=False)

    def __post_init__(self):
        if not len(self.names) == len(self.limits) == len(self.widths) > 0:
            raise ValueError("names, limits and widths must have one entry per free parameter")

    def draws(self, n: int, rng) -> np.ndarray:
        return np.array(
            [np.asarray(self.from_unit(u), dtype=float) for u in rng.random((n, len(self.names)))]
        )


@dataclass(frozen=True)
class Mock:
    """Mock datasets of the true model.

    ``realise(i)`` makes noise realisation ``i`` and returns two callables: the log-likelihood of
    the true model, and its chi-squared. ``expected`` is the mean chi-squared the noise implies.
    """

    realise: Callable
    expected: float
    description: str


def _counts(outcomes) -> dict:
    kinds = [o.kind for o in outcomes]
    split = {k: kinds.count(k) for k in (NAN, INFINITE, EXCEPTION, BAD_GRADIENT)}
    return {
        "evaluations": len(kinds),
        "failures": sum(split.values()),
        "rejected": kinds.count(REJECTED),
        **split,
    }


def _messages(outcomes) -> list[str]:
    """The first few different messages, so a failure can be traced."""
    return list(dict.fromkeys(o.message for o in outcomes if o.message))[:3]


def _probe(name, *, point, metric, unit, value, outcomes, details, uncertainty=None, **extra):
    counts = {**_counts(outcomes), **extra.pop("more_counts", {})}
    probe = {
        "status": None,
        "expectation": None,
        "point": point,
        "reason": None,
        "metric": metric,
        "value": value,
        "unit": unit,
        "counts": counts,
        "details": {**details, "messages": _messages(outcomes)},
    }
    if uncertainty is not None:
        probe["uncertainty"] = uncertainty
    if value is None:
        probe["unknowns"] = {"value": extra.pop("unknown", "No evaluation gave a value")}
    probe.update(pw.judge(name, probe))
    return probe


def not_run(status: str, reason: str, point=None) -> dict:
    return {"status": status, "expectation": None, "point": point, "reason": reason}


# ---- the checks -----------------------------------------------------------------------------


def repeatability(likelihood, parameters, theta, *, point, seed=SEED) -> dict:
    """The same six models, evaluated again by every route."""
    models = np.vstack([theta, parameters.draws(REPEAT_DRAWS, np.random.default_rng(seed))])
    first = [likelihood.evaluate(t) for t in models]
    routes = {"a second call": [likelihood.evaluate(t) for t in models]}
    if likelihood.fresh is not None:
        fresh = likelihood.fresh()
        routes["a fresh compile"] = [likelihood.evaluate(t, fresh) for t in models]
    # The order changes too: a likelihood that remembers its last model shows up here.
    routes["a batch" if likelihood.batch else "another order"] = likelihood.evaluate_many(models)
    routes["a reversed batch" if likelihood.batch else "the reverse order"] = (
        likelihood.evaluate_many(models[::-1])[::-1]
    )
    largest, disagreements, curves = None, 0, []
    for route, again in routes.items():
        disagreements += sum(a.kind != b.kind for a, b in zip(first, again))
        both = [i for i, (a, b) in enumerate(zip(first, again)) if a.kind == b.kind == VALUE]
        if not both:
            continue
        a = np.array([first[i].value for i in both])
        b = np.array([again[i].value for i in both])
        largest = max(largest or 0.0, float(np.max(np.abs(b - a))))
        curve = error_curve_measurement(np.array(both), a, b, parameter_name="model").to_dict()
        curves.append({"route": route, **curve})
    return _probe(
        "repeatability",
        point=point,
        metric="largest_change",
        unit="log_likelihood",
        value=largest,
        outcomes=first + [o for again in routes.values() for o in again],
        details={
            "routes": list(routes),
            "disagreements": disagreements,
            "log_likelihoods": [o.value for o in first],
            "measurements": curves,
        },
    )


def prior_finite(likelihood, parameters, *, draws=PRIOR_DRAWS, seed=SEED) -> dict:
    """Models drawn from the prior: how many fail numerically, and how many are rejected?"""
    outcomes = likelihood.evaluate_many(parameters.draws(draws, np.random.default_rng(seed)))
    prior = {"distribution": "the model's own priors", "parameters": list(parameters.names)}
    failed = np.array([o.kind not in (VALUE, REJECTED) for o in outcomes])
    declined = np.array([o.kind == REJECTED for o in outcomes])
    low, high = wilson_interval(int(failed.sum()), draws)
    return _probe(
        "prior_finite",
        point=None,
        metric="failure_fraction",
        unit="fraction of the prior",
        value=float(failed.mean()),
        uncertainty=(high - low) / 2,
        outcomes=outcomes,
        details={
            "seed": seed,
            "failures": prior_mass_measurement(
                failed, sample_count=draws, seed=seed, prior=prior
            ).to_dict(),
            "rejections": prior_mass_measurement(
                declined, sample_count=draws, seed=seed, prior=prior
            ).to_dict(),
        },
    )


def parameter_limits(likelihood, parameters, theta, *, point) -> dict:
    """Each parameter at, and just inside, each finite prior limit; the others stay put."""
    rows, models = [], []
    for i, (name, (low, high)) in enumerate(zip(parameters.names, parameters.limits)):
        width = high - low if np.isfinite(high - low) else parameters.widths[i]
        for side, limit, inwards in (("lower", low, 1.0), ("upper", high, -1.0)):
            if not np.isfinite(limit):
                continue
            for where, x in (("at", limit), ("inside", limit + inwards * LIMIT_INSET * width)):
                model = np.array(theta, dtype=float)
                model[i] = x
                models.append(model)
                rows.append({"parameter": name, "side": side, "where": where, "x": float(x)})
    if not models:
        return not_run("unsupported", "No free parameter has a finite prior limit", point)
    outcomes = likelihood.evaluate_many(models)
    for row, outcome in zip(rows, outcomes):
        row.update(outcome=outcome.kind, log_likelihood=outcome.value)
    bad = [o.kind not in (VALUE, REJECTED) for o in outcomes]
    return _probe(
        "parameter_limits",
        point=point,
        metric="failure_fraction",
        unit="fraction of the limits tried",
        value=float(np.mean(bad)),
        outcomes=outcomes,
        details={"inset": LIMIT_INSET, "limits": rows},
    )


def smoothness(likelihood, parameters, theta, *, point) -> dict:
    """The likelihood along the gradient check's three directions, over a wide and a narrow window."""
    theta = np.asarray(theta, dtype=np.float64)
    slices, everything = [], []
    for d, v in enumerate(harness.unit_directions(theta, harness.gw.FD_SEED)):
        for window in fd_sweep.SLICE_WINDOWS:
            ts = fd_sweep.slice_ts(window)
            outcomes = likelihood.evaluate_many([theta + t * v for t in ts])
            everything += outcomes
            counts = _counts(outcomes)
            row = {
                "direction": d,
                "window": window,
                "half_width": float(ts[-1]),
                # How far the slice reaches, in the prior width of the parameter it moves most.
                "reach_in_prior_widths": float(np.max(np.abs(ts[-1] * v) / parameters.widths)),
                "failures": counts["failures"],
                "rejected": counts["rejected"],
                "values": [o.value for o in outcomes],
            }
            row.update(pw.slice_class(row["values"], row["failures"], row["rejected"]))
            slices.append(row)
    judged = [s["irregularity"] for s in slices if s["irregularity"] is not None]
    return _probe(
        "smoothness",
        point=point,
        metric="largest_irregularity",
        unit="fraction of the slice's range",
        value=max(judged) if judged else None,
        unknown="Every slice has a failed or rejected model",
        outcomes=everything,
        more_counts=pw.direction_counts(slices),
        details={"seed": harness.gw.FD_SEED, "slices": slices},
    )


def mock_truth(likelihood, mock: Mock | None, *, point, mocks=MOCKS, seed=SEED) -> dict:
    """Chi-squared of the true model over noise realisations: its mean and its scatter.

    It asks nothing of the best fit, and takes its errors from the measured scatter, so it does
    not assume that the maximum is at the truth or that chi-squared is Gaussian.
    """
    if mock is None:
        return not_run("unsupported", "This cell has no simulator of its true model", point)
    outcomes, chi_squareds = [], []
    for i in range(mocks):
        try:
            log_likelihood, chi_squared = mock.realise(i)
        except Exception as exc:  # the simulator failed, not the likelihood
            return not_run("not_measured", f"The simulator failed: {type(exc).__name__}: {exc}")
        outcomes.append(likelihood.attempt(log_likelihood))
        if outcomes[-1].kind == VALUE:
            chi_squareds.append(float(chi_squared()))
    details = {"expected": float(mock.expected), "description": mock.description}
    bias = error = None
    if len(chi_squareds) > 1:
        x = np.array(chi_squareds) / mock.expected
        bias, error = float(x.mean() - 1.0), float(x.std(ddof=1) / np.sqrt(len(x)))
        again = np.random.default_rng(seed).choice(x, size=(2000, len(x)))
        details.update(
            scatter=float(x.std(ddof=1)),
            scatter_uncertainty=float(again.std(axis=1, ddof=1).std()),
            bootstrap_seed=seed,
            gaussian_noise_scatter=float(np.sqrt(2.0 / mock.expected)),
            chi_squareds=chi_squareds,
        )
    return _probe(
        "mock_truth",
        point=point,
        metric="chi_squared_bias",
        unit="fraction of the expected chi-squared",
        value=bias,
        uncertainty=error,
        outcomes=outcomes,
        details=details,
    )


def local_shape(likelihood, parameters, theta, *, point, smooth: dict, backend: str) -> dict:
    """The Hessian at the point, from two gradients per parameter, in units of the prior widths."""
    if backend != "jax" or likelihood.gradient is None:
        return not_run(
            "unsupported", f"Needs JAX gradients; this is the {backend} likelihood", point
        )
    classes = {s["class"] for s in smooth["details"]["slices"]}
    if classes != {"smooth"}:
        found = ", ".join(c for c in pw.SLICE_CLASSES if c in classes - {"smooth"})
        return not_run(
            "unsupported", f"Only for a smooth likelihood; smoothness found: {found}", point
        )
    theta = np.asarray(theta, dtype=np.float64)
    widths = np.asarray(parameters.widths, dtype=np.float64)
    n, outcomes, rows = len(theta), [], []
    for i in range(n):
        ends = []
        for sign in (1.0, -1.0):
            x = theta.copy()
            x[i] += sign * HESSIAN_STEP * widths[i]
            try:
                g = np.asarray(likelihood.gradient(x), dtype=np.float64)
            except Exception as exc:  # the exception is what is being measured
                outcomes.append(likelihood._raised(exc))
                continue
            good = g.shape == (n,) and bool(np.isfinite(g).all())
            outcomes.append(Outcome(VALUE if good else BAD_GRADIENT))
            ends.append(g)
        if len(ends) == 2:
            rows.append((ends[0] - ends[1]) * widths / (2.0 * HESSIAN_STEP))
    details, value, unknown = {"step": HESSIAN_STEP}, None, "A gradient failed"
    if all(o.kind == VALUE for o in outcomes):
        hessian = np.array(rows)
        scale = float(np.abs(hessian).max()) or 1.0
        asymmetry = float(np.abs(hessian - hessian.T).max() / scale)
        curvature, vectors = np.linalg.eigh(-(hessian + hessian.T) / 2.0)
        noise = max(asymmetry, 1.0e-12) * float(np.abs(curvature).max())
        upward = int((curvature < -noise).sum())
        details.update(
            asymmetry=asymmetry,
            curvatures=curvature.tolist(),
            upward_directions=upward,
            lower_bound=bool(curvature[0] <= noise),
            softest_parameter=parameters.names[int(np.abs(vectors[:, 0]).argmax())],
            softest_direction=dict(zip(parameters.names, vectors[:, 0].tolist())),
            hessian=hessian.tolist(),
        )
        unknown = "The likelihood curves upwards here, so it has no width"
        if not upward and curvature[-1] > 0:
            value = float(curvature[-1] / max(curvature[0], noise))
    return _probe(
        "local_shape",
        point=point,
        metric="condition_number",
        unit="dimensionless",
        value=value,
        unknown=unknown,
        outcomes=outcomes,
        details=details,
    )


def run_checks(
    likelihood: Likelihood,
    parameters: Parameters,
    theta,
    *,
    point: str,
    backend: str,
    mock: Mock | None = None,
) -> dict:
    """Every check of one likelihood at one point: ``{name: probe}``, with each one's wall time."""
    probes = {}

    def timed(name, check, *args, **kwargs):
        start = time.perf_counter()
        probes[name] = check(*args, **kwargs)
        probes[name]["elapsed_s"] = round(time.perf_counter() - start, 3)

    timed("repeatability", repeatability, likelihood, parameters, theta, point=point)
    timed("prior_finite", prior_finite, likelihood, parameters)
    timed("parameter_limits", parameter_limits, likelihood, parameters, theta, point=point)
    timed("smoothness", smoothness, likelihood, parameters, theta, point=point)
    timed("mock_truth", mock_truth, likelihood, mock, point=point)
    timed(
        "local_shape",
        local_shape,
        likelihood,
        parameters,
        theta,
        point=point,
        smooth=probes["smoothness"],
        backend=backend,
    )
    return probes
