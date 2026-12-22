"""The six likelihood checks (autolens_profiling#570) on toy likelihoods, each told apart."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from hazards import properties as pr
from hazards import property_cell
from hazards.properties import Likelihood, Mock, Parameters, pw

NAMES = ("a", "b", "c")
PARAMETERS = Parameters(
    names=NAMES,
    limits=((0.0, 1.0),) * 3,
    widths=(0.3413,) * 3,
    from_unit=lambda u: np.asarray(u, dtype=float),
)
THETA = np.array([0.5, 0.4, 0.6])


class Rejected(Exception):
    pass


def quadratic(x):
    return float(-0.5 * np.sum(((np.asarray(x) - 0.45) / 0.1) ** 2))


def jumping(x):
    return quadratic(x) + (0.2 if x[0] + x[1] + x[2] > THETA.sum() + 1e-9 else 0.0)


def kinked(x):
    return quadratic(x) - 20.0 * abs(x[0] - THETA[0])


def noisy(x):
    """Repeatable noise: each model has its own random offset."""
    seed = list(np.asarray(x, dtype=float).tobytes())
    return quadratic(x) + 0.02 * float(np.random.default_rng(seed).normal())


def flat(x):
    return -3.0


def nan_region(x):
    return float("nan") if x[0] > THETA[0] + 1e-7 else quadratic(x)


def rejecting(x):
    if x[0] > THETA[0] + 1e-7:
        raise Rejected("outside the domain")
    return quadratic(x)


def raising(x):
    if x[0] > THETA[0] + 1e-7:
        raise np.linalg.LinAlgError("not positive definite")
    return quadratic(x)


def wrapping(x):
    """An error dressed up as a rejection, as the NumPy analyses do."""
    try:
        return raising(x)
    except np.linalg.LinAlgError as exc:
        raise Rejected from exc


def likelihood(f, **kwargs):
    return Likelihood(call=f, rejection_types=(Rejected,), **kwargs)


def smooth_of(f, **kwargs):
    return pr.smoothness(likelihood(f, **kwargs), PARAMETERS, THETA, point="p")


def classes(probe):
    return {s["class"] for s in probe["details"]["slices"]}


@pytest.fixture
def agreed(monkeypatch):
    """Every tolerance agreed: the only change a human makes."""
    for row in pw.TOLERANCES.values():
        monkeypatch.setitem(row, "agreed", True)


# ---- each toy told apart --------------------------------------------------------------------


@pytest.mark.parametrize(
    "f, expected",
    [
        (quadratic, {"smooth"}),
        (jumping, {"jump"}),
        (kinked, {"kink"}),
        (flat, {"flat"}),
        (nan_region, {"broken"}),
        (raising, {"broken"}),
        (wrapping, {"broken"}),
        (rejecting, {"interrupted"}),
    ],
)
def test_every_slice_of_a_toy_is_told_apart(f, expected):
    assert classes(smooth_of(f)) == expected


def test_noise_shows_as_rough_in_the_window_where_it_dominates():
    probe = smooth_of(noisy)
    assert {s["class"] for s in probe["details"]["slices"] if s["window"] == "narrow"} == {"rough"}


@pytest.mark.parametrize(
    "f, smoothness, prior",
    [
        (quadratic, "passed", "passed"),
        (jumping, "failed", "passed"),
        (kinked, "failed", "passed"),
        (noisy, "failed", "passed"),
        (flat, "failed", "passed"),
        (nan_region, "failed", "failed"),
        (raising, "failed", "failed"),
        (wrapping, "failed", "failed"),
        (rejecting, "inconclusive", "passed"),
    ],
)
def test_verdicts_once_the_tolerances_are_agreed(agreed, f, smoothness, prior):
    assert smooth_of(f)["status"] == smoothness
    assert pr.prior_finite(likelihood(f), PARAMETERS)["status"] == prior


@pytest.mark.parametrize("f", [quadratic, jumping, kinked, noisy, flat])
def test_an_unagreed_tolerance_is_inconclusive_and_still_reports_the_value(f):
    probe = smooth_of(f)
    assert probe["status"] == "inconclusive"
    assert "Not yet agreed: irregularity_v1" in probe["reason"]
    assert probe["value"] is not None and probe["threshold_id"] == "irregularity_v1"
    assert ("would pass" in probe["reason"]) == (f is quadratic)


@pytest.mark.parametrize("f, kind", [(nan_region, "nan"), (raising, "exceptions")])
def test_a_numerical_failure_decides_without_any_tolerance(f, kind):
    assert not any(row["agreed"] for row in pw.TOLERANCES.values())
    for probe in (smooth_of(f), pr.prior_finite(likelihood(f), PARAMETERS)):
        assert probe["status"] == "failed" and "tolerance" not in probe
        assert probe["counts"][kind] == probe["counts"]["failures"] > 0
        assert probe["counts"]["rejected"] == 0


@pytest.mark.parametrize(
    "f, expected",
    [
        (quadratic, {"smooth": 3}),
        (jumping, {"jump": 3}),
        (kinked, {"rough": 3}),
        (noisy, {"rough": 3}),
        (flat, {"flat": 3}),
        (nan_region, {}),
        (raising, {}),
        (rejecting, {}),
    ],
)
def test_each_assessed_direction_is_counted_once(f, expected):
    """A failed or rejected model leaves its direction unassessed, and the reason says so."""
    probe = smooth_of(f)
    counts = {k: n for k, n in probe["counts"].items() if k.startswith("directions_")}
    assert counts == {
        f"directions_{c}": expected.get(c, 0) for c in ("smooth", "jump", "rough", "flat")
    }
    assert ("rough direction" in probe["reason"]) == (f is kinked)
    if f is rejecting:
        assert "Directions not assessed: 3 of 3" in probe["reason"]


@pytest.mark.parametrize(
    "classes, expected",
    [
        (("smooth", "flat"), "flat"),
        (("flat", "kink"), "rough"),
        (("spike", "jump"), "jump"),
        (("broken", "jump"), "jump"),
        (("interrupted", "rough"), "rough"),
        (("unresolved", "smooth"), None),
        (("broken", "flat"), None),
    ],
)
def test_the_most_serious_slice_decides_a_direction(classes, expected):
    assert pw.direction_class(classes) == pw.direction_class(classes[::-1]) == expected


# ---- slices ---------------------------------------------------------------------------------

T = np.linspace(-1.0, 1.0, 41)


def _class(values):
    return pw.slice_class([float(v) for v in values], 0, 0)


@pytest.mark.parametrize("at", [-0.51, -0.5, 0.0, 0.013, 0.42])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_jump_and_a_kink_are_located_and_told_apart(at, sign):
    curve = np.exp(-(T**2)) + 0.5 * T
    jump = _class(curve + sign * 0.1 * (T > at))
    kink = _class(curve + sign * 0.8 * np.abs(T - at))
    assert jump["class"] == "jump" and kink["class"] == "kink"
    [found] = jump["breaks"]
    assert found["size"] == pytest.approx(0.1, rel=0.05)
    assert T[found["after_point"]] <= at + 1e-12 and T[found["after_point"] + 1] > at - 1e-12


def test_a_narrow_dip_is_a_spike_and_not_called_a_jump():
    """A logarithmic dip, as where a critical curve crosses an image of a point source."""
    assert _class(np.log(np.abs(T - 0.013)) - T**2)["class"] == "spike"


def test_a_break_at_the_end_of_a_slice_is_a_spike():
    assert _class(T + 0.5 * (T > 0.88))["class"] == "spike"


def test_a_curve_too_fine_for_the_spacing_is_unresolved_not_rough():
    assert _class(np.sin(12.0 * T))["class"] == "unresolved"
    assert _class(np.random.default_rng(1).normal(size=41))["class"] == "rough"


def test_rounding_noise_is_not_roughness():
    noise = np.random.default_rng(2).normal(size=41) * 1.0e-12
    probe = _class(1.0e4 + 1.0e-9 * T + noise)
    assert probe["class"] in ("smooth", "flat")
    assert probe["irregularity"] == 0.0


# ---- counting -------------------------------------------------------------------------------


def test_a_rejected_model_is_never_a_failure():
    probe = pr.prior_finite(likelihood(rejecting), PARAMETERS)
    assert probe["counts"]["failures"] == 0 and probe["counts"]["rejected"] > 50
    assert probe["counts"]["evaluations"] == 256 and probe["value"] == 0.0
    assert "not counted as failures" in probe["reason"]


def test_a_rejection_is_an_assertion_or_a_declared_exception_type_and_nothing_else():
    declined = likelihood(quadratic, accepts=lambda x: x[0] < 0.5)
    assert declined.evaluate([0.6, 0, 0]).kind == pr.REJECTED
    assert declined.evaluate([0.4, 0, 0]).kind == pr.VALUE
    x = THETA + 0.1
    assert likelihood(rejecting).evaluate(x).kind == pr.REJECTED
    assert Likelihood(call=rejecting).evaluate(x).kind == pr.EXCEPTION
    wrapped = likelihood(wrapping).evaluate(x)
    assert wrapped.kind == pr.EXCEPTION and "LinAlgError" in wrapped.message
    for bad, kind in ((np.nan, pr.NAN), (np.inf, pr.INFINITE), (-np.inf, pr.INFINITE)):
        assert likelihood(lambda _, bad=bad: bad).evaluate(x).kind == kind


def test_a_likelihood_that_rejects_everything_is_inconclusive():
    probe = pr.prior_finite(likelihood(quadratic, accepts=lambda x: False), PARAMETERS)
    assert probe["status"] == "inconclusive" and "were rejected" in probe["reason"]


def test_a_batch_that_raises_is_asked_again_one_model_at_a_time():
    def batch(xs):
        return np.array([raising(x) for x in xs])

    alone = pr.prior_finite(likelihood(raising), PARAMETERS)
    batched = pr.prior_finite(likelihood(raising, batch=batch), PARAMETERS)
    assert alone["counts"] == batched["counts"]


# ---- repeatability --------------------------------------------------------------------------


def batch_of(f):
    return lambda xs: np.array([f(x) for x in xs])


def test_an_exact_repeat_passes_without_an_agreed_tolerance():
    f = likelihood(quadratic, batch=batch_of(quadratic), fresh=lambda: quadratic)
    probe = pr.repeatability(f, PARAMETERS, THETA, point="p")
    assert probe["status"] == "passed" and probe["value"] == 0.0
    assert probe["counts"]["evaluations"] == 30
    assert probe["details"]["routes"] == [
        "a second call",
        "a fresh compile",
        "a batch",
        "a reversed batch",
    ]


def test_a_small_batch_difference_needs_the_tolerance(agreed):
    for shift, status in ((1e-9, "passed"), (1e-3, "failed")):
        f = likelihood(quadratic, batch=batch_of(lambda x, s=shift: quadratic(x) + s))
        probe = pr.repeatability(f, PARAMETERS, THETA, point="p")
        assert probe["status"] == status and probe["value"] == pytest.approx(shift, rel=1e-3)


def test_a_value_alone_but_none_in_a_batch_fails():
    f = likelihood(quadratic, batch=lambda xs: np.full(len(xs), np.nan))
    probe = pr.repeatability(f, PARAMETERS, THETA, point="p")
    assert probe["status"] == "failed" and probe["details"]["disagreements"] == 12


def test_a_likelihood_that_remembers_its_last_model_does_not_repeat(agreed):
    last = [0.0]

    def warm(x):
        value = quadratic(x) + 1e-3 * last[0]
        last[0] = float(x[0])
        return value

    assert pr.repeatability(likelihood(warm), PARAMETERS, THETA, point="p")["status"] == "failed"


# ---- limits, mocks, local shape ---------------------------------------------------------------


def test_parameter_limits_tries_each_limit_and_just_inside():
    edge = likelihood(lambda x: float("nan") if min(x) <= 0 else float(np.sum(np.log(x))))
    probe = pr.parameter_limits(edge, PARAMETERS, THETA, point="p")
    assert probe["counts"]["evaluations"] == 12
    bad = [(r["side"], r["where"]) for r in probe["details"]["limits"] if r["outcome"] != "value"]
    assert bad == [("lower", "at")] * 3 and probe["status"] == "failed"
    assert (
        pr.parameter_limits(likelihood(quadratic), PARAMETERS, THETA, point="p")["status"]
        == "passed"
    )


def test_parameter_limits_is_unsupported_without_limits():
    free = Parameters(NAMES, ((-np.inf, np.inf),) * 3, (1.0,) * 3, PARAMETERS.from_unit)
    probe = pr.parameter_limits(likelihood(quadratic), free, THETA, point="p")
    assert probe["status"] == "unsupported" and "counts" not in probe


def gaussian_mock(factor=1.0, n=50):
    def realise(i):
        noise = np.random.default_rng(i).normal(size=n)
        chi_squared = factor * float(noise @ noise)
        return lambda: -0.5 * chi_squared, lambda: chi_squared

    return Mock(realise=realise, expected=n, description="n unit normals")


def test_mock_truth_reports_bias_and_scatter_with_errors(agreed):
    good = pr.mock_truth(likelihood(quadratic), gaussian_mock(), point="p")
    biased = pr.mock_truth(likelihood(quadratic), gaussian_mock(1.5), point="p")
    assert good["status"] == "passed" and biased["status"] == "failed"
    assert biased["value"] == pytest.approx(0.5, abs=3 * biased["uncertainty"])
    assert good["counts"]["evaluations"] == 32
    details = good["details"]
    assert details["scatter"] == pytest.approx(
        details["gaussian_noise_scatter"], abs=4 * details["scatter_uncertainty"]
    )


def test_mock_truth_failures_and_missing_simulators():
    broken = Mock(lambda i: (lambda: float("nan"), lambda: 1.0), 1.0, "nan")
    assert pr.mock_truth(likelihood(quadratic), broken, point="p")["status"] == "failed"
    assert pr.mock_truth(likelihood(quadratic), None, point="p")["status"] == "unsupported"
    no_data = Mock(lambda i: 1 / 0, 1.0, "no data")
    assert pr.mock_truth(likelihood(quadratic), no_data, point="p")["status"] == "not_measured"


def shape_of(f, backend="jax", gradient=None, smooth=None):
    return pr.local_shape(
        likelihood(f, gradient=gradient),
        PARAMETERS,
        THETA,
        point="p",
        smooth=smooth or smooth_of(quadratic),
        backend=backend,
    )


def curved(*widths):
    """The gradient of a Gaussian with these widths."""
    return lambda x: -(np.asarray(x) - 0.45) / np.array(widths) ** 2


def test_local_shape_finds_the_least_constrained_parameter(agreed):
    probe = shape_of(quadratic, gradient=curved(0.1, 1.0, 0.1))
    assert probe["status"] == "passed" and probe["value"] == pytest.approx(100.0, rel=1e-6)
    assert probe["details"]["softest_parameter"] == "b"
    assert probe["counts"]["evaluations"] == 6
    assert shape_of(quadratic, gradient=curved(1e-3, 10.0, 0.1))["status"] == "failed"


def test_local_shape_off_a_peak_or_with_a_bad_gradient(agreed):
    saddle = shape_of(quadratic, gradient=lambda x: np.array([1.0, -1.0, -1.0]) * x)
    assert saddle["status"] == "inconclusive" and saddle["value"] is None
    crooked = shape_of(quadratic, gradient=lambda x: -np.array([x[0] + x[1], x[1], x[2]]))
    assert crooked["status"] == "inconclusive" and "inexact" in crooked["reason"]
    broken = shape_of(quadratic, gradient=lambda x: np.full(3, np.nan))
    assert broken["status"] == "failed" and broken["counts"]["gradients"] == 6


@pytest.mark.parametrize(
    "backend, f, word", [("numba", quadratic, "numba"), ("jax", jumping, "jump")]
)
def test_local_shape_is_unsupported_off_smooth_jax(backend, f, word):
    probe = shape_of(f, backend=backend, gradient=curved(1, 1, 1), smooth=smooth_of(f))
    assert probe["status"] == "unsupported" and word in probe["reason"]


# ---- the witness ----------------------------------------------------------------------------


def witness(f=quadratic, backend="jax", **changes):
    smooth_jax = {"gradient": curved(0.1, 0.1, 0.1)} if backend == "jax" else {}
    probes = pr.run_checks(
        likelihood(f, batch=batch_of(f), **smooth_jax),
        PARAMETERS,
        THETA,
        point="toy",
        backend=backend,
        mock=gaussian_mock(),
    )
    return property_cell.witness(
        probes,
        parameters=PARAMETERS,
        theta=THETA,
        point="toy",
        point_description="A toy point",
        backend=backend,
        dataset_type="imaging",
        variant="delaunay",
        instrument="hst",
        setup_id=f"{backend}_cpu_dense_fp64",
        host="hpc_ral_cpu",
        autolens_version="2026.11.12.1",
        device={"backend": "cpu"},
        **changes,
    )


@pytest.mark.parametrize("f", [quadratic, jumping, kinked, noisy, nan_region, rejecting, raising])
def test_every_toy_writes_a_valid_witness(f):
    doc = json.loads(json.dumps(witness(f), allow_nan=False))
    assert pw.validate(doc) == [] and tuple(doc["probes"]) == pw.CHECKS


def test_the_witness_says_which_backend_and_which_rejection_rule():
    doc = witness(backend="numba")
    assert doc["backend"] == "numba" and "FitException" in doc["rejection_rule"]
    assert doc["probes"]["local_shape"]["status"] == "unsupported"
    doc["backend"] = "jax"
    assert any("match setup_id" in e for e in pw.validate(doc))


def test_no_tolerance_is_agreed_yet_and_a_witness_cannot_claim_one_is():
    assert not any(row["agreed"] for row in pw.TOLERANCES.values())
    doc = witness()
    doc["tolerances"]["irregularity_v1"]["agreed"] = True
    assert any("is not agreed" in e for e in pw.validate(doc))


def test_agreeing_the_tolerances_is_the_only_change_a_verdict_needs(monkeypatch):
    before = witness()["probes"]
    for row in pw.TOLERANCES.values():
        monkeypatch.setitem(row, "agreed", True)
    after = witness()["probes"]
    open_checks = {n for n, p in before.items() if p["status"] == "inconclusive"}
    assert open_checks == {"smoothness", "mock_truth", "local_shape"}
    for name in open_checks:
        assert after[name]["status"] == "passed" and after[name]["value"] == before[name]["value"]


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda p: p["smoothness"].update(status="passed"), "verdict disagrees"),
        (lambda p: p["smoothness"]["details"]["slices"][0].update({"class": "jump"}), "slice rule"),
        (lambda p: p["prior_finite"]["counts"].update(failures=1), "do not add up"),
        (lambda p: p["prior_finite"].update(score=1), "grade of the whole"),
        (lambda p: p["smoothness"]["counts"].update(directions_smooth=2), "direction counts"),
        (lambda p: p["smoothness"]["counts"].update(directions_flat=1), "direction counts"),
        (lambda p: p["smoothness"]["counts"].pop("directions_flat"), "direction counts"),
        (lambda p: p.pop("mock_truth"), "exactly"),
        (lambda p: p["mock_truth"].update(point="elsewhere"), "point must name"),
        (lambda p: p["mock_truth"]["details"].pop("scatter"), "incomplete"),
    ],
)
def test_the_validator_refuses_a_tampered_witness(edit, message):
    doc = copy.deepcopy(witness())
    edit(doc["probes"])
    assert any(message in e for e in pw.validate(doc)), pw.validate(doc)


# ---- real PyAutoFit models --------------------------------------------------------------------


@pytest.fixture
def model():
    af = pytest.importorskip("autofit")
    model = af.Model(af.ex.Gaussian)
    model.centre = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)
    model.normalization = af.GaussianPrior(mean=2.0, sigma=0.5)
    model.sigma = af.UniformPrior(lower_limit=1.0, upper_limit=3.0)
    model.add_assertion(model.normalization > 1.5)
    return model


class Analysis:
    def __init__(self, error=None):
        self.error = error

    def log_likelihood_function(self, instance):
        if self.error is not None:
            raise self.error
        return -((instance.centre - 0.5) ** 2) - instance.normalization**2 * instance.sigma


def test_parameters_follow_the_models_vector_order(model):
    parameters = property_cell.parameters_from(model)
    assert parameters.names == ("centre", "normalization", "sigma")
    assert parameters.limits == ((0.0, 1.0), (-np.inf, np.inf), (1.0, 3.0))
    assert parameters.widths == pytest.approx((0.3413, 0.5, 0.6826), rel=1e-3)


@pytest.mark.parametrize("route", ["jax_likelihood", "host_likelihood"])
def test_a_broken_model_assertion_is_a_rejection_on_both_routes(model, route):
    if route == "jax_likelihood":
        pytest.importorskip("jax").config.update("jax_enable_x64", True)
    built = getattr(property_cell, route)(model, Analysis())
    good, bad = [0.5, 2.0, 2.0], [0.5, 1.0, 2.0]
    assert built.evaluate(good).value == pytest.approx(-8.0)
    assert built.evaluate(bad).kind == pr.REJECTED
    assert [o.kind for o in built.evaluate_many([good, bad])] == [pr.VALUE, pr.REJECTED]
    if built.fresh is not None:
        assert built.evaluate(good, built.fresh()).value == pytest.approx(-8.0)
        assert built.gradient(np.array(good)) == pytest.approx([0.0, -8.0, -4.0])


def test_a_fit_exception_is_a_rejection_unless_it_wraps_another_error(model):
    from autofit.exc import FitException

    theta = [0.5, 2.0, 2.0]
    plain = property_cell.host_likelihood(model, Analysis(FitException("no")))
    assert plain.evaluate(theta).kind == pr.REJECTED
    wrapped = FitException()
    wrapped.__cause__ = np.linalg.LinAlgError("singular")
    dressed = property_cell.host_likelihood(model, Analysis(wrapped))
    assert dressed.evaluate(theta).kind == pr.EXCEPTION
