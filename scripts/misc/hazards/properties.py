"""Six standard checks of one likelihood, on plain callables (autolens_profiling#570).

========================  ===========  =====================================================
Check                     Evaluations  Question
========================  ===========  =====================================================
``repeatability``         30, or 24    Same answer again, freshly compiled and in a batch? 24
                                       when nothing is compiled (numba).
``prior_finite``          256          A finite value for models drawn from the prior?
``parameter_limits``      4 per limit  A finite value at and just inside each prior limit?
                          pair
``smoothness``            246, plus    Smooth along three directions, at two window sizes?
                          any finer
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
  model's assertions, and whether NumPy can build it), or the call raised one of
  ``Likelihood.rejection_types``. An exception of those types raised from, or while handling,
  another kind of error is a failure: the NumPy analyses wrap every error, a ``LinAlgError``
  included, in ``FitException``;
- **a failure**: NaN, an infinity, or any other exception.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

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
BROKEN_ASSERTION = "a model assertion is broken"
#: A gradient with a non-finite entry.
BAD_GRADIENT = "gradients"


@dataclass(frozen=True)
class Outcome:
    """What one evaluation gave."""

    kind: str
    value: float | None = None
    message: str | None = None


def _earlier(exc):
    """The error ``exc`` was raised from, or while handling (unless ``from None`` hid it)."""
    if exc.__cause__ is not None:
        return exc.__cause__
    return None if exc.__suppress_context__ else exc.__context__


def _scalar(value) -> float:
    if np.shape(value) != ():
        raise ValueError(f"a log-likelihood of shape {np.shape(value)}, not one number")
    return float(value)


class TraceFailed(Exception):
    """The likelihood's Python raised while JAX traced it, before any model was evaluated."""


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
    #: Exceptions of ``call`` that decline a model. Empty on JAX, where one is raised while tracing
    #: (it condemns the route, not one model) or inside a callback (a numerical failure).
    rejection_types: tuple = ()
    #: Exceptions of ``accepts`` that decline a model, besides ``rejection_types``.
    accepts_types: tuple = ()

    @staticmethod
    def _raised(exc: Exception, types: tuple = ()) -> Outcome:
        chain = [exc]
        while (earlier := _earlier(chain[-1])) is not None and earlier not in chain:
            chain.append(earlier)
        declined = all(isinstance(e, types) for e in chain)
        message = " from ".join(f"{type(e).__name__}: {e}" for e in chain)
        return Outcome(REJECTED if declined else EXCEPTION, message=message[:300])

    def attempt(self, operation) -> Outcome:
        """The outcome of ``operation()``, which returns a log-likelihood of one model."""
        return self._attempt(operation, self.rejection_types)

    def _attempt(self, operation, types: tuple = ()) -> Outcome:
        try:
            value = _scalar(operation())
        except Exception as exc:  # the exception is what is being measured
            return self._raised(exc, types)
        if np.isnan(value):
            return Outcome(NAN)
        return Outcome(VALUE, value) if np.isfinite(value) else Outcome(INFINITE)

    def _declined(self, theta) -> Outcome | None:
        """The outcome when ``accepts`` settles it before the likelihood is called."""
        if self.accepts is None:
            return None
        try:
            return None if self.accepts(theta) else Outcome(REJECTED, message=BROKEN_ASSERTION)
        except Exception as exc:
            return self._raised(exc, self.rejection_types + self.accepts_types)

    def evaluate(self, theta, call: Callable | None = None) -> Outcome:
        call = self.call if call is None else call
        return self._declined(theta) or self.attempt(lambda: call(theta))

    def _batch(self, chunk) -> np.ndarray:
        padded = np.concatenate([chunk, np.repeat(chunk[-1:], BATCH - len(chunk), axis=0)])
        values = np.asarray(self.batch(padded), dtype=np.float64)
        if values.shape != (BATCH,):
            raise ValueError(f"a batch of {BATCH} gave shape {values.shape}")
        return values[: len(chunk)]

    def _batched(self, chunk) -> list[Outcome]:
        """The batch route's outcomes. It is never replaced by the one-at-a-time route.

        When a batch raises, each model gets a batch of its own, to find the ones responsible. If
        none is, the batch route failed for all of them. So it did when the error is
        ``TraceFailed``, and asking again would only trace it again. A batch that raises never
        declines a model.
        """
        try:
            return [self._attempt(lambda v=v: v) for v in self._batch(chunk)]
        except Exception as exc:
            failed = [Outcome(EXCEPTION, message=self._raised(exc).message)] * len(chunk)
            if isinstance(exc, TraceFailed):
                return failed
            alone = [self._attempt(lambda t=t: self._batch(t[None])[0]) for t in chunk]
            return alone if any(o.kind == EXCEPTION for o in alone) else failed

    def evaluate_many(self, thetas) -> list[Outcome]:
        """Outcomes of many models, in batches of one size when there is a batch route."""
        thetas = np.asarray(thetas, dtype=np.float64)
        if self.batch is None:
            return [self.evaluate(t) for t in thetas]
        out = [self._declined(t) for t in thetas]
        accepted = [i for i, o in enumerate(out) if o is None]
        for start in range(0, len(accepted), BATCH):
            chosen = accepted[start : start + BATCH]
            for i, outcome in zip(chosen, self._batched(thetas[chosen])):
                out[i] = outcome
        return out

    def declined_but_finite(self, thetas, outcomes) -> list[int]:
        """The models ``accepts`` declined by raising to which the likelihood gives a finite value."""
        raised = [
            i
            for i, o in enumerate(outcomes)
            if o.kind == REJECTED and o.message != BROKEN_ASSERTION
        ]
        thetas, found = np.asarray(thetas, dtype=np.float64), []
        for start in range(0, len(raised), BATCH):
            chosen = raised[start : start + BATCH]
            if self.batch is None:
                answers = [self.attempt(lambda t=t: self.call(t)) for t in thetas[chosen]]
            else:
                answers = self._batched(thetas[chosen])
            found += [i for i, o in zip(chosen, answers) if o.kind == VALUE]
        return found

    def fresh_call(self) -> Callable:
        """``fresh()``, or a call that raises its error, so that route's evaluations fail."""
        try:
            return self.fresh()
        except Exception as exc:
            message = f"could not be built: {self._raised(exc).message}"

        def failed(theta):
            raise RuntimeError(message)

        return failed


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
    ``noise`` records the noise level and where it came from.
    """

    realise: Callable
    expected: float
    description: str
    noise: dict | None = None


def _sample(outcomes) -> dict:
    """The outcomes as the witness records them (``property_witness.outcome_kinds``)."""
    not_values = {}
    for i, o in enumerate(outcomes):
        if o.kind != VALUE:
            not_values.setdefault(o.kind, []).append(i)
    return {"values": [o.value for o in outcomes], "not_values": not_values}


def _messages(outcomes) -> list[str]:
    """The first few different messages, so a failure can be traced."""
    return list(dict.fromkeys(o.message for o in outcomes if o.message))[:3]


def _probe(name, *, point, metric, unit, outcomes, details, unknown="No evaluation gave a value"):
    """The probe of a check: its value, counts and verdict all follow from ``details``."""
    found = pw.measured(name, details)
    probe = {
        "status": None,
        "expectation": None,
        "point": point,
        "reason": None,
        "metric": metric,
        "value": found["value"],
        "unit": unit,
        "counts": found["counts"],
        "details": {**details, **found["derived"], "messages": _messages(outcomes)},
    }
    if "uncertainty" in found:
        probe["uncertainty"] = found["uncertainty"]
    unknowns = {k: unknown for k in ("value", "uncertainty") if probe.get(k, 0) is None}
    if unknowns:
        probe["unknowns"] = unknowns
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
        fresh = likelihood.fresh_call()
        routes["a fresh compile"] = [likelihood.evaluate(t, fresh) for t in models]
    # The order changes too: a likelihood that remembers its last model shows up here.
    routes["a batch" if likelihood.batch else "another order"] = likelihood.evaluate_many(models)
    routes["a reversed batch" if likelihood.batch else "the reverse order"] = (
        likelihood.evaluate_many(models[::-1])[::-1]
    )
    outcomes = [first, *routes.values()]
    return _probe(
        "repeatability",
        point=point,
        metric="largest_change",
        unit="log_likelihood",
        outcomes=[o for route in outcomes for o in route],
        details={"seed": seed, "routes": list(routes), "samples": list(map(_sample, outcomes))},
    )


def prior_finite(
    likelihood, parameters, *, draws=PRIOR_DRAWS, seed=SEED, backend: str | None = None
) -> dict:
    """Models drawn from the prior: how many fail numerically, and how many are rejected?"""
    models = parameters.draws(draws, np.random.default_rng(seed))
    outcomes = likelihood.evaluate_many(models)
    return _probe(
        "prior_finite",
        point=None,
        metric="failure_fraction",
        unit="fraction of the prior",
        outcomes=outcomes,
        details={
            "seed": seed,
            "prior": {
                "distribution": "the model's own priors",
                "parameters": list(parameters.names),
            },
            "sample": _sample(outcomes),
            # Not among the evaluations: how often the backend would miss a declined model.
            "declined_but_finite": likelihood.declined_but_finite(models, outcomes)
            if backend == "jax" or likelihood.accepts_types
            else None,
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
    return _probe(
        "parameter_limits",
        point=point,
        metric="failure_fraction",
        unit="fraction of the limits tried",
        outcomes=outcomes,
        details={"inset": LIMIT_INSET, "limits": rows},
    )


def smoothness(likelihood, parameters, theta, *, point) -> dict:
    """The likelihood along the gradient check's three directions, over a wide and a narrow window.

    ``property_witness.examine`` asks for finer samples around an irregularity, at most
    ``property_witness.MAX_EXTRA`` a slice, to tell a narrow smooth feature from a break.
    """
    theta = np.asarray(theta, dtype=np.float64)
    slices, everything = [], []
    for d, v in enumerate(harness.unit_directions(theta, harness.gw.FD_SEED)):
        for window in fd_sweep.SLICE_WINDOWS:
            ts = fd_sweep.slice_ts(window)

            def sample(steps, v=v):
                outcomes = likelihood.evaluate_many([theta + t * v for t in steps])
                everything.extend(outcomes)
                return _sample(outcomes)

            row = {
                "direction": d,
                "window": window,
                "half_width": float(ts[-1]),
                # How far the slice reaches, in the prior width of the parameter it moves most.
                "reach_in_prior_widths": float(np.max(np.abs(ts[-1] * v) / parameters.widths)),
                **sample(ts),
                "zooms": [],
            }
            while (zoom := pw.examine(row)[1]) is not None:
                places = zoom["start"] + zoom["step"] * np.arange(zoom["points"])
                finer = sample(ts[0] + places * (ts[1] - ts[0]))
                row["zooms"].append({"start": zoom["start"], "step": zoom["step"], **finer})
            slices.append(row)
    return _probe(
        "smoothness",
        point=point,
        metric="largest_irregularity",
        unit="fraction of the slice's range",
        unknown="Every slice has a failed or rejected model",
        outcomes=everything,
        details={"seed": harness.gw.FD_SEED, "slices": slices},
    )


def mock_truth(likelihood, mock: Mock | None, *, point, mocks=MOCKS) -> dict:
    """Chi-squared of the true model over noise realisations: its mean and its scatter.

    It asks nothing of the best fit, and takes its errors from the measured scatter, so it does
    not assume that the maximum is at the truth or that chi-squared is Gaussian.
    """
    if mock is None:
        return not_run("unsupported", "This cell has no simulator of its true model", point)
    outcomes, chi_squareds, lost = [], [], []
    for i in range(mocks):
        try:
            log_likelihood, chi_squared = mock.realise(i)
        except Exception as exc:  # the simulator failed, not the likelihood
            lost.append(f"{type(exc).__name__}: {exc}")
            continue
        outcome = likelihood.attempt(log_likelihood)
        if outcome.kind == VALUE:
            again = likelihood.attempt(chi_squared)
            if again.kind == VALUE:
                chi_squareds.append(again.value)
            else:
                outcome = again
        outcomes.append(outcome)
    if not outcomes:
        return not_run("not_measured", f"The simulator failed: {lost[0] if lost else 'no mocks'}")
    return _probe(
        "mock_truth",
        point=point,
        metric="chi_squared_bias",
        unit="fraction of the expected chi-squared",
        unknown="Fewer than three mocks gave a value",
        outcomes=outcomes,
        details={
            "expected": float(mock.expected),
            "description": mock.description,
            "noise": mock.noise,
            "simulator_failures": len(lost),
            "simulator_messages": list(dict.fromkeys(lost))[:3],
            "sample": _sample(outcomes),
            "chi_squareds": chi_squareds,
        },
    )


def local_shape(likelihood, parameters, theta, *, point, smooth: dict, backend: str) -> dict:
    """The Hessian at the point, from two gradients per parameter, in units of the prior widths."""
    if backend != "jax" or likelihood.gradient is None:
        return not_run(
            "unsupported", f"Needs JAX gradients; this is the {backend} likelihood", point
        )
    if len(parameters.names) < 2:
        return not_run("unsupported", "Needs two or more free parameters to compare", point)
    if "details" not in smooth:
        return not_run("unsupported", "Needs the smoothness check, which was not measured", point)
    classes = {s["class"] for s in smooth["details"]["slices"]} - {"below_rounding"}
    if classes != {"smooth"}:
        found = ", ".join(c for c in pw.SLICE_CLASSES if c in classes - {"smooth"})
        return not_run(
            "unsupported", f"Only for a smooth likelihood; smoothness found: {found}", point
        )
    theta = np.asarray(theta, dtype=np.float64)
    n, outcomes = len(theta), []
    for i in range(n):
        for sign in (1.0, -1.0):
            x = theta.copy()
            x[i] += sign * HESSIAN_STEP * parameters.widths[i]
            try:
                g = np.asarray(likelihood.gradient(x), dtype=np.float64)
            except Exception as exc:  # the exception is what is being measured
                outcomes.append(likelihood._raised(exc))
                continue
            good = g.shape == (n,) and bool(np.isfinite(g).all())
            outcomes.append(Outcome(VALUE, g.tolist()) if good else Outcome(BAD_GRADIENT))
    return _probe(
        "local_shape",
        point=point,
        metric="condition_number",
        unit="dimensionless",
        unknown="A gradient failed, or this point is not inside a peak",
        outcomes=outcomes,
        details={
            "step": HESSIAN_STEP,
            "parameters": list(parameters.names),
            "widths": list(map(float, parameters.widths)),
            "gradients": _sample(outcomes),
        },
    )


def run_checks(
    likelihood: Likelihood,
    parameters: Parameters,
    theta,
    *,
    point: str,
    backend: str,
    mock: Mock | None = None,
    family: str | None = None,
) -> dict:
    """Every check of one likelihood at one point: ``{name: probe}``, with each one's wall time.

    ``family`` is the likelihood's ``dataset_type``, for the tolerances agreed for it only.
    """
    probes = {}

    def timed(name, check, *args, **kwargs):
        start = time.perf_counter()
        try:
            probes[name] = check(*args, **kwargs)
            if "details" in probes[name]:
                probes[name].update(pw.judge(name, probes[name], family=family))
        except Exception as exc:  # one check must not lose the others
            reason = f"The check stopped: {type(exc).__name__}: {exc}"[:300]
            probes[name] = not_run("not_measured", reason)
        probes[name]["elapsed_s"] = round(time.perf_counter() - start, 3)

    timed("repeatability", repeatability, likelihood, parameters, theta, point=point)
    timed("prior_finite", prior_finite, likelihood, parameters, backend=backend)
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
